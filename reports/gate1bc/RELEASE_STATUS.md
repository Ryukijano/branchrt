# Gate-1b/c Python Packaging Release Status

**Date:** 2026-12-28T11:20Z
**Host:** Windows local dev host, Python 3.13.16, pytest 9.2.0, pinned cargo/rustc 1.95.0 (MSVC host) plus `stable-x86_64-pc-windows-gnullvm` cargo/rustc 1.100.1 for the successful offline Rust checks
**Scope:** `.gitignore`, `crates/branchrt-py/**`, and this report only. No commit, push, publish, upload, or network-dependent packaging check was performed.

## Verdict

**PACKAGING HYGIENE FIXED LOCALLY — NOT RELEASE-READY.**

The `.gitignore` defect is fixed: `crates/branchrt-py/python/` is no longer hidden, and the pure-Python API files are now visible to git as untracked source files. The future Maturin inputs are statically consistent, and offline Rust/Python checks pass. However, the files remain **uncommitted by explicit instruction**, no Maturin executable is installed on this host, no wheel/sdist was built here, and the only preserved native artifact is a Linux/aarch64 `.so` that cannot exercise the native tests on Windows.

## 1. `.gitignore` investigation and fix

### Before the fix

`.gitignore` line 5 was:

```gitignore
crates/branchrt-py/python/
```

Exact pre-fix `git check-ignore -v` result:

```text
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python/branchrt
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python/branchrt/__init__.py
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python/branchrt/api.py
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python/branchrt/py.typed
.gitignore:5:crates/branchrt-py/python/  crates/branchrt-py/python/branchrt/_native.abi3.so
```

This mattered twice:

1. git could not track the pure-Python API layer; and
2. Maturin's mixed Rust/Python layout includes non-ignored files from `python-source` in build outputs, so ignoring the whole source tree would also prevent a clean future wheel/sdist from carrying the Python layer.

The committed `HEAD` state before this task contained only these `crates/branchrt-py` files:

```text
crates/branchrt-py/Cargo.lock
crates/branchrt-py/Cargo.toml
crates/branchrt-py/README.md
crates/branchrt-py/pyproject.toml
crates/branchrt-py/src/dlpack.rs
crates/branchrt-py/src/engine.rs
crates/branchrt-py/src/errors.rs
crates/branchrt-py/src/handles.rs
crates/branchrt-py/src/lib.rs
crates/branchrt-py/src/python.rs
crates/branchrt-py/tests/contract_tests.rs
crates/branchrt-py/tests_py/test_bindings.py
```

Exact `HEAD` probes:

```text
ABSENT_IN_HEAD crates/branchrt-py/python/branchrt/__init__.py
ABSENT_IN_HEAD crates/branchrt-py/python/branchrt/api.py
ABSENT_IN_HEAD crates/branchrt-py/python/branchrt/py.typed
ABSENT_IN_HEAD crates/branchrt-py/tests_py/test_api_layers.py
ABSENT_IN_HEAD crates/branchrt-py/python/branchrt/_native.abi3.so
ABSENT_IN_HEAD crates/branchrt-py/python/branchrt/__pycache__/__init__.cpython-313.pyc
```

### After the fix

`.gitignore` now keeps Python source visible while ignoring generated artifacts (`.gitignore:6-17,25-28`). Exact post-fix probes:

```text
NOT_IGNORED crates/branchrt-py/python
NOT_IGNORED crates/branchrt-py/python/branchrt
NOT_IGNORED crates/branchrt-py/python/branchrt/__init__.py
NOT_IGNORED crates/branchrt-py/python/branchrt/api.py
NOT_IGNORED crates/branchrt-py/python/branchrt/py.typed
IGNORED crates/branchrt-py/python/branchrt/_native.abi3.so :: .gitignore:26:*.so
IGNORED crates/branchrt-py/python/branchrt/__pycache__/api.cpython-313.pyc :: .gitignore:7:__pycache__/
```

Current non-ignored untracked files under `crates/branchrt-py`:

```text
crates/branchrt-py/python/branchrt/__init__.py
crates/branchrt-py/python/branchrt/api.py
crates/branchrt-py/python/branchrt/py.typed
crates/branchrt-py/tests_py/test_api_layers.py
```

Current owned-path status:

```text
 M .gitignore
 D crates/branchrt-py/Cargo.lock
 M crates/branchrt-py/Cargo.toml
 M crates/branchrt-py/pyproject.toml
?? crates/branchrt-py/python/
?? crates/branchrt-py/tests_py/test_api_layers.py
?? reports/gate1bc/
```

The untracked state is intentional because committing was explicitly forbidden.

## 2. Packaging hygiene changes made

1. **`.gitignore`**
   - Removed the overly broad `crates/branchrt-py/python/` ignore rule.
   - Added `.pytest_cache/`, `*.pyd`, `*.whl`, `crates/branchrt-py/build/`, and `crates/branchrt-py/dist/` to the generated-artifact rules.
   - Left the pre-existing `*.so` rule intact, so the preserved local Linux native artifact stays untracked and is not accidentally packaged as source.

2. **`crates/branchrt-py/pyproject.toml`**
   - Raised the build requirement to `maturin>=1.17.1,<2.0` (`pyproject.toml:1-5`). This matches the version already reported as verified on Spark and avoids older workspace/locked-sdist failure modes.
   - Added `[project.urls] Repository = "https://github.com/Ryukijano/branchrt"` (`pyproject.toml:19-20`).
   - Added `locked = true` for Maturin builds (`pyproject.toml:27-28`) so release builds must respect the checked-in workspace lockfile.

3. **`crates/branchrt-py/Cargo.toml`**
   - Added `repository = "https://github.com/Ryukijano/branchrt"` (`Cargo.toml:7`).
   - Corrected the stale workspace comment: this crate is a parent-workspace member and uses the repository-root `Cargo.lock` (`Cargo.toml:10-11`).
   - Added synchronized `version = "0.1.0"` alongside the existing path dependencies on `branchrt-core`, `branchrt-sched`, and `branchrt-arena` (`Cargo.toml:19-22`).

4. **`crates/branchrt-py/Cargo.lock`**
   - Removed the redundant nested standalone lockfile. Workspace and Maturin builds use the repository-root `Cargo.lock`; a nested member lockfile is ignored in normal workspace builds and can drift independently.
   - `cargo package --list` still reports a `Cargo.lock` entry in the package file list after the removal, so package generation retains lockfile provenance without keeping a second tracked copy.

No file outside the authorized paths was edited. Existing tests and the Linux native artifact were not deleted or overwritten.

## 3. Preserved Linux native artifact

The existing artifact is still present and byte-preserved:

```text
path: crates/branchrt-py/python/branchrt/_native.abi3.so
file: ELF 64-bit LSB shared object, ARM aarch64, version 1 (SYSV), dynamically linked, BuildID[sha1]=5a4593b54857461c9009b09a514bff76419a44ff, with debug_info, not stripped
size_bytes: 13304752
mtime: 2026-12-26 17:48:20 +0000
sha256: 089dc962636d50d77915dbf3a3964bbf549f7855d87bbdc5beb43d5ee75932a7
```

It remains ignored through `.gitignore:26:*.so` and absent from `HEAD`, as generated native artifacts should be.

## 4. Exact validation results

### Required Python tests

Command (Windows Git Bash equivalent of the requested command):

```bash
PYTHONPATH=crates/branchrt-py/python python -m pytest \
  crates/branchrt-py/tests_py/test_api_layers.py \
  crates/branchrt-py/tests_py/test_bindings.py -q
```

Final result:

```text
.......sssss                                                             [100%]
7 passed, 5 skipped in 0.03s
pytest_rc=0
```

The five skips are the native-extension tests. Diagnostic:

```text
_NATIVE_AVAILABLE=False
extension_suffixes=.cp313-win_amd64.pyd,.pyd
package_file=D:\Projects\branchrt\crates\branchrt-py\python\branchrt\__init__.py
```

This is expected on Windows with only a Linux/aarch64 `_native.abi3.so` artifact present. It is not a pass of the native Python binding on Windows.

### Rust contract and feature checks

```bash
cargo +stable-x86_64-pc-windows-gnullvm test -p branchrt-py --offline
```

Result: `cargo_test_rc=0`; **1/1 unit test passed**, **7/7 integration tests passed**, **0 doc-tests**. No CUDA or network required.

```bash
cargo +stable-x86_64-pc-windows-gnullvm check -p branchrt-py --features python --offline
```

Result: `cargo_check_python_rc=0`.

```bash
cargo +stable-x86_64-pc-windows-gnullvm metadata --locked --offline --no-deps --format-version 1
```

Result: `cargo_metadata_locked_offline=PASS`.

The default pinned MSVC-hosted command `cargo test -p branchrt-py --offline` failed on this Windows shell before running tests because Git Bash exposes `/usr/bin/link.exe` (a coreutils-style `link`) rather than the MSVC linker. Exact diagnostic included `link: missing operand` / `link: extra operand` and `error: could not compile branchrt-py`. This is a local shell/toolchain visibility issue, not a source-test failure; the gnullvm results above are the meaningful offline Rust evidence from this host.

### Static packaging checks (no network)

Python/TOML consistency check result:

```text
pyproject_cargo_static_check=PASS
project.name=branchrt
project.version=0.1.0
cargo.package.version=0.1.0
requires-python=>=3.9
maturin.requirement=maturin>=1.17.1,<2.0
maturin.module-name=branchrt._native
maturin.python-source=python
maturin.features=python,extension-module
maturin.locked=True
repository=https://github.com/Ryukijano/branchrt
```

Byte-compilation and whitespace check:

```text
python -m compileall -q crates/branchrt-py/python crates/branchrt-py/tests_py
compileall_rc=0
git diff --check -- .gitignore crates/branchrt-py/Cargo.toml crates/branchrt-py/pyproject.toml crates/branchrt-py/Cargo.lock
git_diff_check_tracked_rc=0
```

`git diff --check` emitted only the host's existing LF-to-CRLF working-copy warnings for `.gitignore` and `pyproject.toml`; it reported no whitespace errors in tracked modifications. A separate trailing-whitespace scan of the untracked Python source/test files returned `python_untracked_whitespace_check=PASS`.

Cargo package file-list check:

```bash
cargo +stable-x86_64-pc-windows-gnullvm package -p branchrt-py \
  --list --allow-dirty --offline
```

Result `cargo_package_list_rc=0`, with this exact file list:

```text
.cargo_vcs_info.json
Cargo.lock
Cargo.toml
Cargo.toml.orig
README.md
pyproject.toml
python/branchrt/__init__.py
python/branchrt/api.py
python/branchrt/py.typed
src/dlpack.rs
src/engine.rs
src/errors.rs
src/handles.rs
src/lib.rs
src/python.rs
tests/contract_tests.rs
tests_py/test_api_layers.py
tests_py/test_bindings.py
```

Important caveat: because the working tree is dirty and `--allow-dirty` was required, this proves the files are now *visible to packaging machinery*, not that they are committed. `_native.abi3.so` and `__pycache__` files were correctly absent from the package list.

Maturin/build frontend availability on this host:

```text
python -m maturin --version  -> No module named maturin
maturin --version            -> command not found
python -m build --version    -> No module named build
```

Therefore no actual wheel or sdist was built locally.

## 5. Remaining release blockers

1. **None of the packaging fixes is committed.** `HEAD` still lacks `python/branchrt/__init__.py`, `python/branchrt/api.py`, `python/branchrt/py.typed`, and `tests_py/test_api_layers.py`; it also lacks the `.gitignore`, `pyproject.toml`, `Cargo.toml`, nested-lockfile-deletion, and report changes. A clean checkout remains broken until a human explicitly commits the now-visible source files and metadata fixes.
2. **No local wheel/sdist build evidence.** Maturin and `python-build` are absent here. Before release, build with Maturin `1.17.1+` in the Spark/CI environment and inspect the wheel and sdist contents. In particular, verify that path dependencies are vendored/resolved correctly for the parent-workspace layout and that the generated native extension, `api.py`, `__init__.py`, and `py.typed` are present while stale `_native*.so`/`*.pyd` artifacts are absent.
3. **Native Python binding tests did not run on Windows.** Result was `7 passed, 5 skipped`, not `12 passed`. The five native tests must be run on each target platform after a real Maturin build. Prior Spark evidence covers the older binding slice, not this exact final package state.
4. **Direct Cargo crate packaging is not independently resolvable offline.** Exact command `cargo +stable-x86_64-pc-windows-gnullvm package -p branchrt-py --allow-dirty --offline --no-verify` exited `101` because `branchrt-arena` is not in the local crates.io index. This does not block a workspace-local `maturin build`, but it means crates.io-style packaging and any sdist built without Maturin's path-dependency vendoring remain unreleaseable until `branchrt-core`, `branchrt-arena`, and `branchrt-sched` are published or vendoring is explicitly verified.
5. **License texts are absent.** Both Python and Cargo metadata declare `Apache-2.0 OR MIT`, but no `LICENSE`/`LICENSE-APACHE`/`LICENSE-MIT` file exists in the repository packaging inputs inspected here. Adding them requires a human copyright/notice decision and should happen before public distribution.
6. **DLPack correctness is still a release blocker in `branchrt-py`.** The pure-Python public constant is still `DLPACK_FLAG_BITMASK_READ_ONLY = 0x80` in `python/branchrt/__init__.py:52`, while upstream DLPack uses bit 0 (`0x01`); `src/dlpack.rs:132` still exports bool as `(6, 1)` even though upstream `kDLBool` storage is `(6, 8)`. These were not changed because this task was limited to packaging hygiene, but they must be fixed and regression-tested before release. At the time of writing, the outside-scope `branchrt-arena` working tree already contains uncommitted corrections for the arena flag, `byte_offset`, and empty-tensor stride handling; those edits are not owned or validated by this packaging slice. The broader independent audit in `reports/verification/AUDIT_2026-12-28.md` also carries `FAIL_REQUIRES_FIXES_BEFORE_PUBLIC_CLAIMS` and requires separate owner validation/re-audit.
7. **Python version matrix is unverified.** Metadata claims Python `>=3.9` and abi3-py39, but this host ran only Python 3.13.16 and prior Spark evidence used Python 3.12.3. A clean 3.9 or oldest-supported-interpreter smoke test is still required.
8. **No CI wheel matrix exists yet.** No `.github` workflow was added in this minimal slice. Release automation should build/inspect/test Windows, Linux x86_64, and Linux aarch64 wheels without publishing them until explicitly approved.

## 6. Explicit non-actions

- Did not commit, stage, push, open a PR, publish, upload, or contact PyPI/Hugging Face.
- Did not edit `crates/branchrt-core`, `crates/branchrt-arena`, `crates/branchrt-cuda-sys`, `integrations`, `research`, root `README.md`, or pre-existing reports.
- Did not delete or overwrite `python/branchrt/_native.abi3.so` or any existing test.
- Did not use network-dependent package installation or build isolation.
