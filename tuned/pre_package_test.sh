#!/bin/bash
# tuned/pre_package_test.sh <variant> — test the wheel tuned/build.sh made, for ONE variant and ONE CUDA
# toolkit, and write a results log in that toolkit's tree.
#
#   CUDA_TAG=cu134 bash tuned/pre_package_test.sh gb10
#
# The wheel (tuned/build/<cuda-tag>/wheel/torch-*.whl, unstamped) is installed into a throwaway venv
# with the test tooling from tuned/requirements-test.txt, and tested there, so what is tested is the
# artifact package.sh stamps and ships, not a source tree. Scope: tuned/verify_abi.sh,
# tuned/nccl_check.sh (when NCCL is a pinned prebuilt) and the modules in tuned/test_modules.txt
# (test/run_test.py --keep-going -i ...). That list is the recorded decision for
# docs/ARCHITECTURE.md G3, not upstream's whole suite.
#
# The log is tuned/build/<cuda-tag>/releases/PRE_PACKAGE_TEST_RESULTS_<variant>.log and ends with a
# "Pre-package test summary: passed" line; tuned/release.sh refuses to publish unless it shows a pass and is
# newer than the wheel. GPU_TUNED_TEST_MODULES="test_cuda test_nn" runs a custom list instead: its
# log ends with "Partial pre-package test summary" and can never pass that gate.
export PATH="${CONDA_PREFIX:+$CONDA_PREFIX/bin:}$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
set -uo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/pre_package_test.sh <variant>}"
REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPODIR}" || exit 1

# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1

WHEEL="$(ls "${GPU_TUNED_WHEEL_DIR}"/torch-*.whl 2>/dev/null | head -1)"
[[ -n "${WHEEL}" ]] || { echo "ERROR: no wheel in ${GPU_TUNED_WHEEL_DIR}. Run tuned/build.sh ${GPU_TUNED_VARIANT} for ${CUDA_TAG} first." >&2; exit 1; }
BUILD_COMMIT="$(cat "${GPU_TUNED_BUILD_ROOT}/build-commit" 2>/dev/null || true)"
LABEL="$(cat "${GPU_TUNED_BUILD_ROOT}/release-label" 2>/dev/null || true)"
[[ -n "${BUILD_COMMIT}" && -n "${LABEL}" ]] || { echo "ERROR: ${GPU_TUNED_BUILD_ROOT}/build-commit or release-label missing: the last build did not finish. Re-run tuned/build.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
[[ "$(basename "${WHEEL}")" == torch-*"+${GPU_TUNED_VARIANT}.${CUDA_TAG}.${LABEL}-"* ]] \
    || { echo "ERROR: $(basename "${WHEEL}") does not carry label ${GPU_TUNED_VARIANT}.${CUDA_TAG}.${LABEL} from release-label." >&2; exit 1; }
[[ "${BUILD_COMMIT}" != *-dirty ]] || { echo "ERROR: the build was made from a dirty tree (${BUILD_COMMIT}); commit and rebuild." >&2; exit 1; }
git cat-file -e "${BUILD_COMMIT}^{commit}" 2>/dev/null || { echo "ERROR: build commit ${BUILD_COMMIT} is not in this checkout." >&2; exit 1; }
# H6: the wheel must be from the source at HEAD; only tuned/ may differ.
STALE_SRC="$(git diff --name-only "${BUILD_COMMIT}" HEAD -- . ':!tuned' | head -5)"
if [[ -n "${STALE_SRC}" ]]; then
    echo "ERROR: the wheel is from ${BUILD_COMMIT}, but source outside tuned/ changed since:" >&2
    echo "${STALE_SRC}" | sed 's/^/    /' >&2
    echo "  Rebuild (tuned/build.sh ${GPU_TUNED_VARIANT}) before testing." >&2
    exit 1
fi

# Tests not needed for tuned builds (tuned/test_skips.txt): whole modules and test-name substrings, each with
# its reason. They are listed in the log header, never dropped silently. A kind of `test@rtx40` (or
# `module@rtx40,rtx50`) applies only to the named variants; other variants run the test. A test name may also be a
# parenthesized -k expression, e.g. `(TestNN and test_no_grad and not test_no_grad_)`, where a substring is too broad.
SKIP_MODULES=(); SKIP_TESTS=(); SKIP_LOG=()
SKIP_LINE_RE='^[[:space:]]*(module|test)(@([a-z0-9,]+))?[[:space:]]+(\([^()]+\)|[^[:space:]]+)[[:space:]]*(.*)$'
while IFS= read -r line; do
    line="${line%%$'\r'}"
    [[ "${line}" =~ ${SKIP_LINE_RE} ]] || continue
    kind="${BASH_REMATCH[1]}"; only="${BASH_REMATCH[3]}"; name="${BASH_REMATCH[4]}"; reason="${BASH_REMATCH[5]}"
    [[ -n "${reason}" ]] || { echo "ERROR: tuned/test_skips.txt: '${kind} ${name}' has no reason." >&2; exit 1; }
    if [[ -n "${only}" ]]; then
        [[ ",${only}," == *",${GPU_TUNED_VARIANT},"* ]] || continue
        kind="${kind}@${only}"
    fi
    [[ "${kind}" == module* ]] && SKIP_MODULES+=("${name}") || SKIP_TESTS+=("${name}")
    SKIP_LOG+=("${kind} ${name}: ${reason}")
done < <(grep -v '^[[:space:]]*#' tuned/test_skips.txt)
SKIP_EXPR=""
if [[ ${#SKIP_TESTS[@]} -gt 0 ]]; then
    SKIP_EXPR="$(printf '%s or ' "${SKIP_TESTS[@]}")"; SKIP_EXPR="not (${SKIP_EXPR% or })"
fi

MINI=0
if [[ -n "${GPU_TUNED_TEST_MODULES:-}" ]]; then
    read -r -a MODULES <<< "${GPU_TUNED_TEST_MODULES}"
    SCOPE="custom (GPU_TUNED_TEST_MODULES): not a release scope"
    SUMMARY="Partial pre-package test summary"
elif [[ "${GPU_TUNED_TEST_SCOPE:-release}" == mini ]]; then
    MINI=1
    MODULES=()
    SCOPE="mini: a few tests per area from tuned/test_mini.txt + verify_abi.sh${GPU_TUNED_NCCL_DIR:+ + nccl_check.sh}; not a release scope"
    SUMMARY="Mini pre-package test summary"
elif [[ -n "${GPU_TUNED_TEST_SCOPE:-}" && "${GPU_TUNED_TEST_SCOPE}" != release ]]; then
    echo "ERROR: GPU_TUNED_TEST_SCOPE='${GPU_TUNED_TEST_SCOPE}' must be release or mini." >&2; exit 1
else
    mapfile -t MODULES < <(sed -e 's/#.*//' -e 's/[[:space:]]*$//' tuned/test_modules.txt | grep -v '^$')
    SCOPE="tuned/test_modules.txt (${#MODULES[@]} modules) minus tuned/test_skips.txt + verify_abi.sh${GPU_TUNED_NCCL_DIR:+ + nccl_check.sh}"
    SUMMARY="Pre-package test summary"
fi
if [[ ${#SKIP_MODULES[@]} -gt 0 && ${#MODULES[@]} -gt 0 ]]; then
    KEPT=()
    for m in "${MODULES[@]}"; do
        skip=0; for sm in "${SKIP_MODULES[@]}"; do [[ "${m}" == "${sm}" ]] && skip=1; done
        [[ ${skip} -eq 1 ]] || KEPT+=("${m}")
    done
    MODULES=("${KEPT[@]}")
fi
[[ ${MINI} -eq 1 || ${#MODULES[@]} -gt 0 ]] || { echo "ERROR: no test modules selected." >&2; exit 1; }

mkdir -p "${GPU_TUNED_RELEASES_DIR}"
RESULTS_FILE="${GPU_TUNED_RELEASES_DIR}/PRE_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
rm -f "${RESULTS_FILE}"

# The wheel and the test tooling in a clean venv: nothing from the build venv, the repo or the user
# site is on the path (G2).
TESTENV="$(mktemp -d)"
trap 'rm -rf "${TESTENV}"' EXIT
PY="${TESTENV}/venv/bin/python"
python3 -m venv "${TESTENV}/venv" || exit 1
echo "installing $(basename "${WHEEL}") and tuned/requirements-test.txt into a clean venv"
# pip's output goes into the results log (the venv is deleted on exit, and this is the only record of what was installed).
PIP_LOG="${TESTENV}/pip_install.log"
env -u PYTHONPATH -u PYTHONHOME "${PY}" -m pip install "${WHEEL}" -r tuned/requirements-test.txt > "${PIP_LOG}" 2>&1 \
    || { cat "${PIP_LOG}" >&2; echo "ERROR: pip could not install the wheel and test tooling." >&2; exit 1; }

# Tuned builds are single-GPU (docs/ARCHITECTURE.md; tuned/test_skips.txt): the tests see exactly one device, so
# the tests that need two or more GPUs skip themselves even on a multi-GPU dev host. GPU_TUNED_TEST_GPUS
# chooses which one (default 0).
export CUDA_VISIBLE_DEVICES="${GPU_TUNED_TEST_GPUS:-0}"

# The toolkit's own lib dir first, so the host's ld.so.conf (which follows the /usr/local/cuda
# symlink) cannot satisfy cudart/cublas from another toolkit.
export LD_LIBRARY_PATH="${GPU_TUNED_TOOLKIT_LIB_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# The libtorch_cuda-tuned.so a process REALLY loads, from /proc/self/maps, run from an empty directory
# (from the repo root, `import torch` would find the source tree's torch/ first).
cd "${TESTENV}" || exit 1
LIB="$(env -u PYTHONPATH "${PY}" -I -c 'import torch
print(next(l.split()[-1] for l in open("/proc/self/maps") if "libtorch_cuda-tuned.so" in l))')" || { echo "ERROR: import torch failed in the test venv." >&2; exit 1; }
cd "${REPODIR}" || exit 1
[[ "${LIB}" == "${TESTENV}/venv/"* ]] || { echo "ERROR: libtorch_cuda-tuned.so is loaded from ${LIB}, not from the test venv." >&2; exit 1; }
gpu_tuned_verify_toolkit_libs "${LIB}" || { echo "ERROR: libtorch_cuda-tuned.so does not resolve the ${CUDA_TAG} runtime libraries." >&2; exit 1; }
gpu_tuned_verify_arch "${LIB}" "${GPU_TUNED_TORCH_ARCH}" || exit 1

{
    echo "pytorch tuned pre-package test run -- variant=${GPU_TUNED_VARIANT} cuda=${CUDA_VER} (${CUDA_TAG})"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit:  $(git rev-parse HEAD)"
    echo "build:   ${BUILD_COMMIT} (label ${LABEL})"
    echo "wheel:   $(basename "${WHEEL}") sha256 $(sha256sum "${WHEEL}" | awk '{print $1}')"
    echo "torch:   $(cd "${TESTENV}" && "${PY}" -I -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))' 2>&1 | tail -1)"
    echo "nccl:    ${GPU_TUNED_NCCL_URL:-in-tree}"
    echo "tools:   $("${PY}" -m pip freeze 2>/dev/null | grep -iE '^(pytest|expecttest|hypothesis|numpy|setuptools|ninja|triton)[=@ ]' | tr '\n' ' ')"
    echo "scope:   ${SCOPE}"
    echo "devices: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (single-GPU: multi-GPU tests are not part of a tuned build's scope)"
    echo "modules: ${MODULES[*]:-<mini: see tuned/test_mini.txt>}"
    for l in "${SKIP_LOG[@]}"; do echo "not run (tuned/test_skips.txt): ${l}"; done
    echo "skips by design: multi-GPU NCCL/distributed tests skip on a single-GPU host (counted in the output below); everything outside the module list above is not run."
    echo "gates: wheel installed in a clean venv; libtorch_cuda-tuned.so loaded from it; toolkit libs resolve under ${CUDA_HOME}; single-arch ${GPU_TUNED_TORCH_ARCH}; build commit ${BUILD_COMMIT} == HEAD outside tuned/"
    echo ""
} > "${RESULTS_FILE}"

{
    echo "=== venv setup (throwaway venv, deleted on exit) ==="
    echo "--- pip install output ---"
    cat "${PIP_LOG}"
    echo "--- pip freeze ---"
    "${PY}" -m pip freeze 2>&1
    echo "--- triton ---"
    (cd "${TESTENV}" && env -u PYTHONPATH "${PY}" -I -c 'import triton; print("triton", triton.__version__)' 2>&1 | tail -1)
    echo ""
} >> "${RESULTS_FILE}"

STATUS=0
echo "=== tuned/verify_abi.sh ===" | tee -a "${RESULTS_FILE}"
bash tuned/verify_abi.sh "${GPU_TUNED_VARIANT}" "${TESTENV}/venv" 2>&1 | tee -a "${RESULTS_FILE}"
[[ ${PIPESTATUS[0]} -eq 0 ]] || { STATUS=1; echo "verify_abi.sh FAILED" | tee -a "${RESULTS_FILE}"; }

if [[ -n "${GPU_TUNED_NCCL_DIR:-}" ]]; then
    echo "" | tee -a "${RESULTS_FILE}"
    echo "=== tuned/nccl_check.sh ===" | tee -a "${RESULTS_FILE}"
    bash tuned/nccl_check.sh "${GPU_TUNED_VARIANT}" "${TESTENV}/venv" 2>&1 | tee -a "${RESULTS_FILE}"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || { STATUS=1; echo "nccl_check.sh FAILED" | tee -a "${RESULTS_FILE}"; }
fi

# run_test.py puts the repo root first on sys.path while it imports upstream's test tooling, which
# would load the source tree's torch/ (no built libraries). Import the wheel's torch first, from the
# test/ directory, then run the script in this interpreter.
echo "" | tee -a "${RESULTS_FILE}"
if [[ ${MINI} -eq 1 ]]; then
    # Mini tier: for each line of tuned/test_mini.txt, run the named tests with pytest through the test file's
    # own entry point, from test/ (so sys.path[0] is test/ and torch is the wheel's). A line passes when it
    # ends with passes only and at least one test really ran.
    echo "=== mini tier (tuned/test_mini.txt) ===" | tee -a "${RESULTS_FILE}"
    while IFS= read -r line; do
        line="${line%%#*}"; line="${line%"${line##*[![:space:]]}"}"
        [[ -n "${line}" ]] || continue
        file="${line%% *}"; expr="$(sed -e 's/^[^[:space:]]*[[:space:]]*//' <<< "${line}")"
        [[ "${expr}" == "-" ]] && expr=""
        kexpr="${expr:+(${expr})}"
        if [[ -n "${SKIP_EXPR}" ]]; then kexpr="${kexpr:+${kexpr} and }${SKIP_EXPR}"; fi
        out="$(cd "${REPODIR}/test" && env -u PYTHONPATH "${PY}" -bb "${file}" --use-pytest ${kexpr:+-k "${kexpr}"} </dev/null 2>&1)"; rc=$?
        summary="$(grep -E '^=+ .*(passed|failed|skipped|error|no tests ran).* in [0-9.]+s' <<< "${out}" | tail -1)"
        passed="$(sed -n 's/.*[ =]\([0-9][0-9]*\) passed.*/\1/p' <<< "${summary}")"
        if [[ ${rc} -eq 0 && "${passed:-0}" -gt 0 ]]; then
            echo "  ok:   ${file}${expr:+ -k ${expr}}: ${summary//=/}" | tee -a "${RESULTS_FILE}"
        else
            echo "  FAIL: ${file}${expr:+ -k ${expr}} (exit ${rc}; ${summary:-no pytest summary})" | tee -a "${RESULTS_FILE}"
            tail -15 <<< "${out}" | sed 's/^/        /' | tee -a "${RESULTS_FILE}"
            STATUS=1
        fi
    done < tuned/test_mini.txt
else
    # run_test.py puts the repo root first on sys.path while it imports upstream's test tooling, which
    # would load the source tree's torch/ (no built libraries). Import the wheel's torch first, from the
    # test/ directory, then run the script in this interpreter, in the real __main__ module: importing torch
    # imports multiprocessing.spawn, which aliases __mp_main__ to the __main__ of that moment. Under
    # runpy.run_path, run_test.py's classes live in a temporary module, so the parent cannot unpickle a
    # worker's TestFailure (__mp_main__.TestFailure); the pool's result thread dies and pool.join() hangs.
    echo "=== test/run_test.py --keep-going${SKIP_EXPR:+ --pytest-k-expr '${SKIP_EXPR}'} -i ${MODULES[*]} ===" | tee -a "${RESULTS_FILE}"
    # tuned/pytest_plugins/tuned_skip_reasons.py records why tests skip (run_test.py appends its own -rfEX after any
    # extra argument, so -rs cannot be added from here). Its directory is the only thing on PYTHONPATH, for the
    # test subprocesses; this wrapper runs with -I and ignores it.
    export GPU_TUNED_SKIP_LOG="${TESTENV}/skip_reasons.tsv"
    export GPU_TUNED_RAN_LOG="${TESTENV}/ran_tests.tsv"
    (cd "${REPODIR}/test" && env PYTHONPATH="${REPODIR}/tuned/pytest_plugins" "${PY}" -I -c '
import __main__, sys
import torch
assert torch.__file__.startswith(sys.prefix), torch.__file__
k = sys.argv[1]
sys.argv = ["run_test.py", "--keep-going", "-p", "tuned_skip_reasons"] + (["--pytest-k-expr", k] if k else []) + ["-i", *sys.argv[2:]]
__main__.__file__ = "run_test.py"
with open("run_test.py", encoding="utf-8") as f:
    code = compile(f.read(), "run_test.py", "exec")
exec(code, __main__.__dict__)
' "${SKIP_EXPR}" "${MODULES[@]}") 2>&1 | tee -a "${RESULTS_FILE}"
    [[ ${PIPESTATUS[0]} -eq 0 ]] || STATUS=1
    # run_test.py does not count a pytest INTERNALERROR (e.g. a crash while collecting) as a failure, and such a
    # module runs no test at all. Fail on either: every module in scope must have run (passed or failed) a test.
    if grep -q '^INTERNALERROR>' "${RESULTS_FILE}"; then
        STATUS=1; echo "FAILED: pytest INTERNALERROR in the run above (a module may not have run)" | tee -a "${RESULTS_FILE}"
    fi
    {
        echo ""
        echo "=== tests run per module (passed or failed; skipped and deselected not counted) ==="
        for m in "${MODULES[@]}"; do
            n="$(grep -c "^test/${m}\.py"$'\t' "${GPU_TUNED_RAN_LOG}" 2>/dev/null)"
            echo "  ${n:-0}  ${m}"
            [[ "${n:-0}" -gt 0 ]] || { STATUS=1; echo "FAILED: no test ran in ${m}"; }
        done
    } | tee -a "${RESULTS_FILE}"
    grep -q '^FAILED: no test ran in ' "${RESULTS_FILE}" && STATUS=1
    if [[ -s "${GPU_TUNED_SKIP_LOG}" ]]; then
        # Multi-GPU is matched on the reason text, so the count is a lower bound on tests that need more than one GPU.
        MULTI_RE='(multi|multiple|2\+|at least 2|two|more than one).{0,12}(gpu|cuda|device)|world.?size|p2p|(only )?one gpu'
        {
            echo ""
            echo "=== skipped tests by reason (count, module, reason; top 40) ==="
            sort "${GPU_TUNED_SKIP_LOG}" | uniq -c | sort -rn | head -40 | cut -c1-220
            echo "skipped in total: $(wc -l < "${GPU_TUNED_SKIP_LOG}"); reason text mentions multi-GPU (p2p, one GPU, ...): $(cut -f2- "${GPU_TUNED_SKIP_LOG}" | grep -ciE "${MULTI_RE}")"
        } | tee -a "${RESULTS_FILE}"
    fi
fi

echo "" >> "${RESULTS_FILE}"
if [[ "${STATUS}" -eq 0 ]]; then
    echo "=== ${SUMMARY}: passed ===" | tee -a "${RESULTS_FILE}"
else
    echo "=== ${SUMMARY}: FAILED (see above) ===" | tee -a "${RESULTS_FILE}"
fi
echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "${RESULTS_FILE}"
echo "Results written to ${RESULTS_FILE}"
exit "${STATUS}"
