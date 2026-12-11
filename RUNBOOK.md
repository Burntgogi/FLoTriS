# FLoTriS Operations Runbook (`v0.2.0-beta.1`)

This runbook covers installing, running, securing, monitoring and rolling back the three FLoTriS
command-line tools shipped by this repository:

| CLI | Module | Purpose |
| --- | --- | --- |
| `flotris-proxy` | `fn_adapter.proxy_server` | OpenAI-compatible policy proxy in front of an inference server |
| `flotris-apex` | `fn_adapter.repo_apex` | Isolated multi-candidate patch verification for a Git repository |
| `flotris-bench` | `fn_adapter.upstream_bench_runner` | Upstream benchmark runner (HumanEval+, AIME, LiveCodeBench) |

Every flag named in this document exists in `--help` of the corresponding CLI.

---

## 1. Install

```bash
git clone https://github.com/Burntgogi/FLoTriS.git
cd FLoTriS
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                    # core: pytest + jsonschema
python -m pytest -q                                 # optional suites skip cleanly without extras
```

Optional extras:

| Extra | Installs | Needed for |
| --- | --- | --- |
| `pip install -e ".[dev]"` | `hypothesis`, `numpy` | property-based test suites, `eval_harness` statistics |
| `pip install -e ".[bench]"` | `datasets`, `numpy`, `sympy` | `flotris-bench` dataset loading and math grading |
| `pip install -e ".[train]"` | `torch`, `numpy` | research trainer modules and their tests |

Runtime requirements: Python 3.11+, `git` on `PATH` (unified-diff candidates are applied with
`git apply` inside a temporary directory), Node.js 18+ only for JavaScript repositories.

---

## 2. Run the proxy (`flotris-proxy`)

```bash
export STRATA_API_KEY="<upstream-api-key>"          # forwarded to the upstream only
flotris-proxy \
  --host 127.0.0.1 --port 18091 \
  --upstream http://127.0.0.1:18081 \
  --backend-family auto \
  --plain-default-loop-passes 1 \
  --adaptive-superloop --adaptive-require-delegation \
  --compact-tool-output \
  --omit-super-scale
```

### Backend family selection (`--backend-family`)

| Value | Behaviour |
| --- | --- |
| `auto` (default) | Model ids that explicitly name Qwen 3.8 / Flash-Next / Looped (`qwen3.8`, `qwen-3.8`, `qwen38`, `flash-next`, `looped`) pass through with loop fields. **Every other id, including unknown ids, is treated as `openai_generic`**: `loop_passes`, `super_scale`, `loop_cd_omega`, `fn_loop_delegate` and `X-FN-Loop-Delegate` are stripped. |
| `qwen38_looped` | Force looped behaviour. Use this when a looped server is exposed under an alias such as `qwen-agent`. |
| `qwen4_moe`, `qwen3_hybrid`, `openai_generic` | Force a non-looped family (loop fields always stripped). |
| `none` | No sanitisation at all (exact passthrough). |

Hard overrides that apply on top of any family:

- `--omit-loop-passes`: never forward `loop_passes` / `loop_cd_omega` / `fn_loop_delegate`.
- `--omit-super-scale`: never inject `super_scale` (recommended for vanilla upstreams).

### Health and telemetry

```bash
curl -s http://127.0.0.1:18091/health              # forwarded to the upstream
curl -s http://127.0.0.1:18091/fn-proxy/stats      # proxy counters (local)
```

If the upstream is down, refuses connections or times out, the proxy answers with a JSON body
and **HTTP 502** (unreachable) or **HTTP 504** (timeout). The client connection is not dropped,
so an empty reply (`curl: (52)`) points to a client or network problem, not to the upstream.

Optional trace log for offline audit: `--trace-log /var/log/flotris/proxy_trace.jsonl`.

---

## 3. Security model

### 3.1 APEX HTTP endpoints are disabled by default

`POST /fn-proxy/apex-verify` and `POST /fn-proxy/apex-repo-verify` run repository test commands and
generated tests, which means they execute code. Without `--enable-apex-http` both endpoints answer:

```
HTTP 403  {"error": "APEX HTTP verification endpoints are disabled by default; start proxy with --enable-apex-http"}
```

### 3.2 Enabling them

```bash
export FLOTRIS_APEX_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
flotris-proxy --host 127.0.0.1 --port 18091 --upstream http://127.0.0.1:18081 \
  --enable-apex-http --apex-auth-token-env FLOTRIS_APEX_TOKEN
```

If the variable named by `--apex-auth-token-env` (default `FLOTRIS_APEX_TOKEN`) is unset or empty,
the proxy generates a random token (`secrets.token_urlsafe(32)`) at startup and prints it **only to
stderr**. An enabled endpoint is never unauthenticated.

Every APEX request must pass all of the following checks:

| Check | Rejection |
| --- | --- |
| No browser `Origin` header (blocks cross-origin CSRF from web pages) | `403` |
| `Authorization: Bearer <token>`, compared in constant time (`hmac.compare_digest`) | `401` |
| `Content-Type: application/json` (blocks CORS "simple" `text/plain` posts) | `415` |
| `test_cmd` contains no shell metacharacters (`&&`, `\|\|`, `;`, `\|`, `&`, backticks, `$(`, `>`, `<`, newlines) | `400` |

Example request:

```bash
curl -s http://127.0.0.1:18091/fn-proxy/apex-repo-verify \
  -H "Authorization: Bearer $FLOTRIS_APEX_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"repo_dir": "/srv/checkouts/myrepo", "issue": "Fix clamp bounds",
       "test_cmd": "pytest -q",
       "candidates": [{"name": "A", "unified_diff": "..."}, {"name": "B", "unified_diff": "..."}]}'
```

### 3.3 Test command execution

`flotris-apex` and the HTTP endpoint run the repository's `test_cmd`:

- **without a shell** (`shell=False`). A string command is split with `shlex`. On Windows the
  executable is resolved through `PATH`/`PATHEXT`, so `npm test` runs `npm.cmd` and `pytest -q` runs
  `pytest.exe`. Arguments passed to `.cmd`/`.bat` shims are additionally restricted;
- with an **allowlisted environment**: `PATH`, `SYSTEMROOT`, `WINDIR`, `COMSPEC`, `PATHEXT`, `TEMP`,
  `TMP`, `TMPDIR`, `HOME`, `USERPROFILE`, `LANG`, `LC_ALL`, `PYTHONPATH`, `VIRTUAL_ENV`,
  `CONDA_PREFIX`, `NODE_PATH`, `APPDATA`, `LOCALAPPDATA`, plus non-secret OS/toolchain locations
  (`SYSTEMDRIVE`, `PROCESSOR_ARCHITECTURE`, `NUMBER_OF_PROCESSORS`, `GOPATH`, `GOROOT`, `GOCACHE`,
  `GOMODCACHE`, `CARGO_HOME`, `RUSTUP_HOME`). Secrets such as `STRATA_API_KEY`,
  `FLOTRIS_APEX_TOKEN`, `OPENAI_API_KEY`, `AWS_*` or `GH_TOKEN` are **not** inherited;
- with the repository's own pytest plugins left enabled (no forced `PYTEST_DISABLE_PLUGIN_AUTOLOAD`),
  so `addopts` that depend on plugins keep working. Only the isolated generated-test worker disables
  plugin autoload.

Even with these controls, candidate patches and test commands are code that runs on the host.
Run the proxy on loopback, under a dedicated low-privilege account, and only against repositories
you trust.

### 3.4 OS isolation boundary & disposable container execution

`flotris-apex`, `/fn-proxy/apex-*`, and `flotris-hetero` isolate runs using temporary copies,
`shell=False`, and allowlisted environment variables. **These are not an OS-level sandbox**: test
commands and model-generated tests execute as host child processes and still have access to the
host filesystem (outside the copy) and network.

Never run untrusted repositories or unverified external oracle bundles directly on a workstation.
Instead, run `flotris-apex` or `flotris-hetero` inside a disposable, network-disabled container
with only the target repository mounted read-only:

```bash
docker run --rm --network=none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  --cap-drop=ALL --security-opt=no-new-privileges \
  -v /path/to/repo:/workspace/repo:ro \
  python:3.11-slim \
  bash -lc 'cp -a /workspace/repo /tmp/work && flotris-apex --repo /tmp/work ...'
```

### 3.5 General proxy authentication (non-loopback binds)

`flotris-proxy` binds `127.0.0.1` by default. If you bind a non-loopback address (for example
`--host 0.0.0.0`), the proxy refuses to start unless `FLOTRIS_PROXY_TOKEN` (configurable via
`--proxy-auth-token-env`) is set:

```bash
export FLOTRIS_PROXY_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
flotris-proxy --host 0.0.0.0 --port 18091 --upstream http://127.0.0.1:18081
```

When proxy authentication is enabled, all routes except `/health` require
`Authorization: Bearer $FLOTRIS_PROXY_TOKEN`, the client's proxy token is never forwarded to the
upstream server, paths are restricted to `/v1/*`, `/models`, `/chat/completions`, `/health`, and
`/fn-proxy/*`, and POST bodies are capped by `--max-body-bytes` (default `32 MiB`).

---

## 4. Verify candidate patches (`flotris-apex`)

```bash
flotris-apex \
  --repo /path/to/repo \
  --issue-file issue.md \
  --test-cmd "pytest -q" \
  --candidate A=cand_a.diff --candidate B=cand_b.diff \
  --base-url http://127.0.0.1:18091 \
  --model Qwen4-35B-A3B --backend-family auto \
  --language auto \
  --out apex_result.json
```

- The live repository is never modified unless `--apply` is passed. All checks run in temporary
  copies that exclude `.git`, caches and build directories.
- `--language auto|python|javascript|go|rust` selects the language adapter (default: detected from
  `--test-cmd` and the touched files). Live runs are verified for Python and JavaScript/Node only.
- Exit codes: `0` when a candidate passed the public `--test-cmd`; **`1`** when every candidate failed
  the public tests, the patch was rejected as unsupported, or `--apply` was requested but nothing
  verified could be applied. The JSON summary is printed (and written to `--out`) in every case.

### `--apply` (fail-closed)

`--apply` writes the winning candidate's files back into `--repo`, byte-for-byte as verified
(existing CRLF line endings are preserved). It refuses to run, and exits `1`, when
`chosen_public_ok` is false or the chosen candidate has no edits. Unified diffs containing any of
the following are rejected during verification and can never be applied:

- file deletions (`deleted file mode`, `+++ /dev/null`, or a file missing after `git apply`);
- renames or copies (`rename from/to`, `copy from/to`, `similarity index`);
- file mode changes (`old mode` / `new mode`);
- binary content (`Binary files`, `GIT binary patch`, NUL bytes, or non-UTF-8 results).

Apply such changes manually after review.

---

## 5. Benchmarks (`flotris-bench`)

```bash
pip install -e ".[bench]"
flotris-bench --help
```

`flotris-bench` accepts `--backend-family` like the other CLIs. The offline multi-language PR suite
needs no model server:

```bash
python -m fn_adapter.bench_multilang_pr --mode offline_deterministic
```

---

## 6. Deployment checklist

1. `pip install -e .` in a fresh virtual environment, then `python -m pytest -q`; expect
   `0 failed, 0 errors` (optional suites may be skipped).
2. Start `flotris-proxy` on `127.0.0.1` and check `curl /health` and `curl /fn-proxy/stats`.
3. Send one plain chat request through the proxy and confirm the upstream accepts it. For a
   non-looped upstream, confirm `backend_fields_stripped` increases in `/fn-proxy/stats` when a
   client sends `loop_passes`.
4. Enable `--enable-apex-http` only when an IDE or agent integration needs it. Set
   `FLOTRIS_APEX_TOKEN`, and check that a request without the token returns `401`.

---

## 7. Rollback

The proxy holds no persistent state apart from the optional `--trace-log` file. Every step below can
be reversed.

1. **Bypass the proxy**: point clients back at the upstream URL (for example
   `http://127.0.0.1:18081/v1`) and stop `flotris-proxy`. The upstream server is never modified.
2. **Disable the APEX HTTP API only**: restart `flotris-proxy` without `--enable-apex-http`. Both
   endpoints return `403` again. Rotate `FLOTRIS_APEX_TOKEN` if it may have leaked.
3. **Restore looped behaviour for an aliased looped server**: if a looped server behind an alias
   such as `qwen-agent` lost its `loop_passes` after upgrading to `v0.2.0-beta.1`, restart with
   `--backend-family qwen38_looped`.
4. **Revert an `--apply`**: `flotris-apex` only writes the files listed in `applied_files` of its JSON
   summary. Revert them with `git -C /path/to/repo checkout -- <files>` (or `git restore`), or
   `git stash` to keep a copy.
5. **Downgrade the package**: in the clone, `git checkout <previous tag or commit>` (for example
   `v0.1.0-beta.1`) and run `pip install -e .` again. Note that earlier versions do not have the APEX HTTP
   authentication described in section 3.

---

## 8. Troubleshooting

| Symptom | Cause | Action |
| --- | --- | --- |
| `403` from `/fn-proxy/apex-*` | APEX HTTP disabled, or the request carries an `Origin` header | Start with `--enable-apex-http`; call from a non-browser client |
| `401` from `/fn-proxy/apex-*` | Missing or wrong Bearer token | Send `Authorization: Bearer $FLOTRIS_APEX_TOKEN` |
| `415` from `/fn-proxy/apex-*` | Wrong `Content-Type` | Send `Content-Type: application/json` |
| `400 test_cmd contains a shell metacharacter` | Chained or redirected command | Use a single command, or wrap it in a script inside the repository |
| `502` / `504` from `/v1/*` or `/health` | Upstream down or slow | Check the upstream process and `--upstream` URL |
| Upstream `HTTP 400` about `loop_passes` | Looped fields sent to a non-looped server | Use `--backend-family auto` (default) or `--omit-loop-passes` |
| `flotris-apex` exit `1` with `git apply failed: unsupported patch` | Deletion, rename, mode change or binary patch | Review and apply the change manually |
| Repository tests need a secret environment variable | Secrets are not inherited by `test_cmd` | Provide test-only values through the repository's own test configuration |
