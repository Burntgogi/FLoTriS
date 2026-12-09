"""Persistent isolated Python subprocess worker for fast grading and test execution.

Eliminates per-test-case Python/pytest cold-start overhead (50x-200x faster) while preserving
strict process isolation from the parent, parent-side timeout enforcement (kill + respawn on
hang/crash/os._exit), fresh module namespaces per test case, and parent-side result verification.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import Any

_MAX_FRAME_BYTES = 32 * 1024 * 1024

_WORKER_CODE = r"""
import ast, builtins, contextvars, importlib, io, json, os, struct, sys, traceback, types, warnings

proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
_dn_r = os.open(os.devnull, os.O_RDONLY)
_dn_w = os.open(os.devnull, os.O_WRONLY)
os.dup2(_dn_r, 0)
os.dup2(_dn_w, 1)
os.close(_dn_r)
os.close(_dn_w)

_MAX_FRAME_BYTES = 32 * 1024 * 1024
_BASE_CWD = os.getcwd()
_BASE_PATH = list(sys.path)
_BASE_ENV = dict(os.environ)
_BASE_WARNINGS = list(warnings.filters)
_BASE_RECLIMIT = sys.getrecursionlimit()
_BASE_INT_MAX_DIGITS = sys.get_int_max_str_digits() if hasattr(sys, "get_int_max_str_digits") else None
_BASE_BUILTINS = dict(builtins.__dict__)
_BASE_MODULES = set(sys.modules.keys())
_CODE_CACHE = {}
_PYTEST_MOD = None
_WORKER_DIRTY = False
_DECIMAL_DEFAULTS = None


def _snapshot_decimal_defaults():
    global _DECIMAL_DEFAULTS
    if _DECIMAL_DEFAULTS is None and "decimal" in sys.modules:
        dec = sys.modules["decimal"]
        dc = dec.DefaultContext
        _DECIMAL_DEFAULTS = (dc.prec, dc.rounding, dc.Emin, dc.Emax, dc.capitals, dc.clamp, dict(dc.traps))


def _restore_decimal_defaults():
    if _DECIMAL_DEFAULTS is not None and "decimal" in sys.modules:
        dec = sys.modules["decimal"]
        prec, rounding, emin, emax, capitals, clamp, traps = _DECIMAL_DEFAULTS
        dc = dec.DefaultContext
        dc.prec = prec
        dc.rounding = rounding
        dc.Emin = emin
        dc.Emax = emax
        dc.capitals = capitals
        dc.clamp = clamp
        dc.clear_flags()
        for k, v in traps.items():
            dc.traps[k] = v
        dec.setcontext(dc.copy())


def _read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = proto_in.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _send(obj):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    proto_out.write(struct.pack(">I", len(data)) + data)
    proto_out.flush()


def _make_io(text=""):
    raw = io.BytesIO(text.encode("utf-8"))
    return io.TextIOWrapper(raw, encoding="utf-8", errors="replace", line_buffering=False, newline=None)


def _make_out():
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding="utf-8", errors="replace", write_through=True)


def _get_code(code_key, code_src, filename):
    if code_key is not None and code_key in _CODE_CACHE:
        return _CODE_CACHE[code_key]
    co = compile(code_src, filename, "exec")
    if code_key is not None:
        if len(_CODE_CACHE) > 32:
            _CODE_CACHE.clear()
        _CODE_CACHE[code_key] = co
    return co


def _cleanup_modules(pre_keys, roots):
    norm_roots = tuple(os.path.normcase(os.path.abspath(r)) for r in roots if r)
    for k in list(sys.modules.keys()):
        if k in pre_keys:
            continue
        if k in ("solution", "_apex_gen_test"):
            sys.modules.pop(k, None)
            continue
        mod = sys.modules.get(k)
        mfile = getattr(mod, "__file__", None)
        if mfile:
            nm = os.path.normcase(os.path.abspath(mfile))
            if any(nm == r or nm.startswith(r + os.sep) for r in norm_roots):
                sys.modules.pop(k, None)
        else:
            mpaths = getattr(mod, "__path__", None)
            if mpaths:
                for mp in mpaths:
                    nm = os.path.normcase(os.path.abspath(str(mp)))
                    if any(nm == r or nm.startswith(r + os.sep) for r in norm_roots):
                        sys.modules.pop(k, None)
                        break


def _can_run_direct_pytest(test_src):
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return None
    # Any import/reference to pytest or unittest, any class, or any pytest setup/teardown hook
    # must execute through real pytest.main to preserve exact collection, fixtures, skips, and hooks.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in ("pytest", "unittest", "_pytest"):
                    return None
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in ("pytest", "unittest", "_pytest"):
                return None
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "*" or bound in ("setup", "teardown") or bound.startswith(("setup_", "teardown_", "pytest_")):
                    return None
        elif isinstance(node, ast.Name) and node.id in ("pytest", "pytestmark", "unittest"):
            return None
    names = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            return None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nm = node.name
            if nm in ("setup", "teardown") or nm.startswith(("setup_", "teardown_", "pytest_")):
                return None
        if isinstance(node, ast.AsyncFunctionDef) and node.name.startswith("test_"):
            return None
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            if node.decorator_list:
                return None
            a = node.args
            if a.args or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg:
                return None
            names.append(node.name)
    return names if names else None


def _run_job(req):
    global _PYTEST_MOD
    kind = req["kind"]
    cwd = req.get("cwd") or _BASE_CWD
    extra_path = req.get("extra_path") or []
    pre_mods = set(sys.modules.keys())
    roots = list(extra_path) + [cwd]
    importlib.invalidate_caches()

    out_raw, out_txt = _make_out()
    err_raw, err_txt = _make_out()
    in_txt = _make_io(req.get("stdin") or "")

    orig_in, orig_out, orig_err = sys.stdin, sys.stdout, sys.stderr
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    sys.stdin, sys.stdout, sys.stderr = in_txt, out_txt, err_txt
    sys.path = list(extra_path) + [cwd] + _BASE_PATH
    try:
        os.chdir(cwd)
        if kind == "lcb_stdin":
            sys.argv = [req.get("filename", "solution.py")]
            rc = 0
            try:
                co = _get_code(req.get("code_key"), req["code"], req.get("filename", "solution.py"))
                ns = {"__name__": "__main__", "__file__": os.path.join(cwd, req.get("filename", "solution.py"))}
                exec(co, ns)
            except SystemExit as exc:
                c = exc.code
                if c is None or c == 0:
                    rc = 0
                elif isinstance(c, int):
                    rc = c
                else:
                    print(c, file=sys.stderr)
                    rc = 1
            except BaseException:
                traceback.print_exc(file=sys.stderr)
                rc = 1
            out_txt.flush(); err_txt.flush()
            return {
                "status": "done",
                "rc": rc,
                "stdout": out_raw.getvalue().decode("utf-8", errors="replace"),
                "stderr": err_raw.getvalue().decode("utf-8", errors="replace")[-1200:],
            }

        if kind == "lcb_functional":
            sys.argv = ["_lcb_driver.py"]
            fn_name = req["func_name"]
            try:
                co = _get_code(req.get("code_key"), req["code"], "solution.py")
                mod = types.ModuleType("solution")
                mod.__file__ = os.path.join(cwd, "solution.py")
                sys.modules["solution"] = mod
                exec(co, mod.__dict__)
                args = [json.loads(line) for line in req["input"].splitlines() if line.strip()]
                fn = getattr(mod, fn_name, None)
                if fn is None and hasattr(mod, "Solution"):
                    fn = getattr(mod.Solution(), fn_name)
                if fn is None:
                    raise AttributeError(f"missing function {fn_name!r}")
                val = fn(*args)
                # Ensure exact JSON round-trip semantics identical to file-backed json.dump
                payload = json.dumps({"ok": True, "value": val})
                return {"status": "ok", "rc": 0, "result_json": payload}
            except SystemExit as exc:
                c = exc.code
                if c is None or c == 0:
                    return {"status": "no_result_file", "rc": 0}
                rc = c if isinstance(c, int) else 1
                if not isinstance(c, int):
                    print(c, file=sys.stderr)
                err_txt.flush()
                return {"status": "done", "rc": rc, "stderr": err_raw.getvalue().decode("utf-8", errors="replace")[-1200:]}
            except BaseException:
                traceback.print_exc(file=sys.stderr)
                err_txt.flush()
                return {"status": "done", "rc": 1, "stderr": err_raw.getvalue().decode("utf-8", errors="replace")[-1200:]}

        if kind == "py_script":
            sys.argv = [req.get("filename", "eval_item.py")]
            rc = 0
            try:
                co = compile(req["script"], req.get("filename", "eval_item.py"), "exec")
                ns = {"__name__": "__main__", "__file__": os.path.join(cwd, req.get("filename", "eval_item.py"))}
                exec(co, ns)
            except SystemExit as exc:
                c = exc.code
                rc = 0 if (c is None or c == 0) else (c if isinstance(c, int) else 1)
            except BaseException:
                traceback.print_exc(file=sys.stderr)
                rc = 1
            out_txt.flush(); err_txt.flush()
            return {
                "status": "done",
                "rc": rc,
                "stdout": out_raw.getvalue().decode("utf-8", errors="replace")[-1200:],
                "stderr": err_raw.getvalue().decode("utf-8", errors="replace")[-1200:],
            }

        if kind == "pytest_unit":
            test_file = req["test_file"]
            test_src = req["test_source"]
            direct_names = _can_run_direct_pytest(test_src)
            if direct_names is not None:
                rc = 0
                try:
                    mod = types.ModuleType("_apex_gen_test")
                    mod.__file__ = test_file
                    exec(compile(test_src, test_file, "exec"), mod.__dict__)
                    for nm in direct_names:
                        fn = mod.__dict__.get(nm)
                        if callable(fn):
                            fn()
                except BaseException:
                    traceback.print_exc(file=sys.stderr)
                    rc = 1
                out_txt.flush(); err_txt.flush()
                out_s = (out_raw.getvalue().decode("utf-8", errors="replace") + "\n" +
                         err_raw.getvalue().decode("utf-8", errors="replace")).strip()
                return {"status": "done", "rc": rc, "output": out_s[-1800:]}
            if _PYTEST_MOD is None:
                import pytest as _pt
                _PYTEST_MOD = _pt
            rc = int(_PYTEST_MOD.main(["-q", "--tb=short", "--noconftest", "-p", "no:cacheprovider", test_file]))
            out_txt.flush(); err_txt.flush()
            out_s = (out_raw.getvalue().decode("utf-8", errors="replace") + "\n" +
                     err_raw.getvalue().decode("utf-8", errors="replace")).strip()
            return {"status": "done", "rc": rc, "output": out_s[-1800:]}

        return {"status": "error", "error": f"unknown kind: {kind}"}
    finally:
        global _WORKER_DIRTY
        sys.stdin, sys.stdout, sys.stderr = orig_in, orig_out, orig_err
        sys.argv = orig_argv
        sys.path = orig_path
        sys.setrecursionlimit(_BASE_RECLIMIT)
        if _BASE_INT_MAX_DIGITS is not None and hasattr(sys, "set_int_max_str_digits"):
            try:
                sys.set_int_max_str_digits(_BASE_INT_MAX_DIGITS)
            except Exception:
                pass
        os.environ.clear()
        os.environ.update(_BASE_ENV)
        warnings.filters[:] = _BASE_WARNINGS
        _restore_decimal_defaults()
        try:
            os.chdir(_BASE_CWD)
        except OSError:
            pass
        _cleanup_modules(pre_mods, roots)
        if builtins.__dict__ != _BASE_BUILTINS:
            _WORKER_DIRTY = True
        elif "decimal" in sys.modules:
            dc = sys.modules["decimal"].DefaultContext
            if _DECIMAL_DEFAULTS is None:
                if (dc.prec, dc.rounding, dc.Emin, dc.Emax, dc.capitals, dc.clamp) != (28, "ROUND_HALF_EVEN", -999999, 999999, 1, 0):
                    _WORKER_DIRTY = True


while True:
    hdr = _read_exact(4)
    if not hdr:
        break
    length = struct.unpack(">I", hdr)[0]
    if length > _MAX_FRAME_BYTES:
        break
    body = _read_exact(length)
    if body is None:
        break
    _snapshot_decimal_defaults()
    try:
        req = json.loads(body.decode("utf-8"))
        # Run each job inside an isolated contextvars.Context so ContextVar-backed stdlib
        # state (including decimal.getcontext()) cannot leak across pooled jobs.
        resp = contextvars.Context().run(_run_job, req)
    except BaseException as exc:
        resp = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    if _WORKER_DIRTY:
        resp["_recycle"] = True
    _send(resp)
    if _WORKER_DIRTY:
        break
"""


class _PersistentWorker:
    def __init__(self, *, max_jobs: int = 400) -> None:
        self._max_jobs = max_jobs
        self._jobs = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()

    def _start(self) -> None:
        env = {
            key: os.environ[key]
            for key in ("SYSTEMROOT", "WINDIR", "PATH", "PYTHONPATH", "TEMP", "TMP", "TMPDIR", "LANG", "APPDATA", "USERPROFILE")
            if key in os.environ
        }
        env["PYTHONUTF8"] = "1"
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        self._q = queue.Queue(maxsize=1)
        popen_kw: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "env": env,
        }
        if os.name != "nt":
            popen_kw["start_new_session"] = True
        self._proc = subprocess.Popen([sys.executable, "-u", "-c", _WORKER_CODE], **popen_kw)
        self._jobs = 0
        proc = self._proc
        q = self._q

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                while True:
                    hdr = proc.stdout.read(4)
                    if not hdr or len(hdr) < 4:
                        q.put(None)
                        return
                    n = struct.unpack(">I", hdr)[0]
                    if n > _MAX_FRAME_BYTES:
                        q.put(None)
                        return
                    buf = bytearray()
                    while len(buf) < n:
                        chunk = proc.stdout.read(n - len(buf))
                        if not chunk:
                            q.put(None)
                            return
                        buf.extend(chunk)
                    q.put(json.loads(buf.decode("utf-8")))
            except Exception:
                try:
                    q.put_nowait(None)
                except Exception:
                    pass

        threading.Thread(target=_reader, daemon=True).start()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                if os.name == "nt":
                    try:
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=2.0,
                        )
                    except Exception:
                        pass
                else:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass

    def run(self, req: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
        with self._lock:
            deadline = time.monotonic() + max(0.05, float(timeout_s))
            if self._proc is None or self._proc.poll() is not None or self._jobs >= self._max_jobs:
                self.close()
                self._start()
            assert self._proc is not None and self._proc.stdin is not None
            payload = json.dumps(req, ensure_ascii=False).encode("utf-8")
            if len(payload) > _MAX_FRAME_BYTES:
                return {"status": "error", "error": "request frame exceeds maximum size"}
            frame = struct.pack(">I", len(payload)) + payload

            def _send_bounded(proc_stdin, rem: float) -> str:
                err_box: list[BaseException] = []
                def _do_write() -> None:
                    try:
                        proc_stdin.write(frame)
                        proc_stdin.flush()
                    except BaseException as exc:
                        err_box.append(exc)
                wt = threading.Thread(target=_do_write, daemon=True)
                wt.start()
                wt.join(timeout=max(0.001, rem))
                if wt.is_alive():
                    return "timeout"
                if err_box:
                    return "oserror" if isinstance(err_box[0], OSError) else "error"
                return "ok"

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                return {"status": "timeout"}
            st = _send_bounded(self._proc.stdin, remaining)
            if st == "timeout":
                self.close()
                return {"status": "timeout"}
            if st != "ok":
                self.close()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"status": "timeout"}
                self._start()
                assert self._proc is not None and self._proc.stdin is not None
                st2 = _send_bounded(self._proc.stdin, remaining)
                if st2 != "ok":
                    self.close()
                    return {"status": "timeout" if st2 == "timeout" else "crashed", "rc": -1}
            self._jobs += 1
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                return {"status": "timeout"}
            try:
                resp = self._q.get(timeout=remaining)
            except queue.Empty:
                self.close()
                return {"status": "timeout"}
            if resp is None:
                rc = self._proc.poll() if self._proc is not None else -1
                self.close()
                return {"status": "crashed", "rc": rc if rc is not None else -1}
            if resp.pop("_recycle", False):
                self.close()
            return resp


_POOL_LOCK = threading.Lock()
_POOL: list[_PersistentWorker] = []


def run_in_worker(req: dict[str, Any], *, timeout_s: float) -> dict[str, Any]:
    """Execute a request in a pooled persistent isolated Python worker."""
    with _POOL_LOCK:
        worker = _POOL.pop() if _POOL else _PersistentWorker()
    try:
        return worker.run(req, timeout_s=timeout_s)
    finally:
        with _POOL_LOCK:
            if len(_POOL) < 8:
                _POOL.append(worker)
            else:
                worker.close()


def _shutdown_pool() -> None:
    with _POOL_LOCK:
        while _POOL:
            _POOL.pop().close()


atexit.register(_shutdown_pool)
