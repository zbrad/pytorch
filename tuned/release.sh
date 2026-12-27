#!/bin/bash
# tuned/release.sh <variant> — run the release gates for the wheel tuned/package.sh made. Stage order:
#   build.sh -> pre_package_test.sh -> package.sh -> post_package_test.sh -> (review and commit
#   tuned/releases/RELEASE_NOTES_<version>.md) -> this -> publish.sh.
# It never builds, tests or packages, and never publishes. If every gate passes it writes a ready-marker
# (RELEASE_READY_<variant>); tuned/publish.sh <variant> publishes exactly what the gates saw.
# docs/ARCHITECTURE.md (zbrad/tuned-common) lists every gate.
#
#   CUDA_TAG=cu134 bash tuned/release.sh gb10
#
# The release is named by the wheel's date label (v<upstream>+<variant>.<cuda>.<YYYYMMDD>[.<seq>]),
# read from package-info.txt and never recomputed here: the notes commit moves HEAD and its date.
# The gates are the common ones in tuned-common (gpu_tuned_release_gates) plus one of this repo's own; all are
# reported together, and no marker is written unless every one passes.
set -uo pipefail

REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/release.sh <variant>}"

# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1
cd "${REPODIR}" || exit 1

INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
TEST_LOG="${GPU_TUNED_RELEASES_DIR}/PRE_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
POST_LOG="${GPU_TUNED_RELEASES_DIR}/POST_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
MARKER="${GPU_TUNED_RELEASES_DIR}/RELEASE_READY_${GPU_TUNED_VARIANT}"
gpu_tuned_release_marker_clear "${MARKER}"

if [[ ! -f "${INFO}" ]]; then
    echo "ERROR: ${INFO} not found -- run 'bash tuned/package.sh ${GPU_TUNED_VARIANT}' at the commit being released first." >&2
    exit 1
fi
info() { sed -n "s/^$1=//p" "${INFO}"; }
RELEASE_TAG="$(info release_tag)"; WHEEL_NAME="$(info wheel)"; WHEEL="${GPU_TUNED_DIST_DIR}/${WHEEL_NAME}"
PACKAGED_COMMIT="$(info commit)"; BASE_VERSION="$(info upstream_version)"
# The compared build artifact is the unstamped wheel in wheel/, not the packaged copy in dist/:
# packaging writes dist/ on every run, so its mtime would move past the test log.
BUILT_WHEEL="${GPU_TUNED_WHEEL_DIR}/${WHEEL_NAME}"
RELEASE_NOTES_FILE="tuned/releases/RELEASE_NOTES_${RELEASE_TAG#v}.md"
RELEASE_TITLE="PyTorch ${BASE_VERSION} — ${GPU_TUNED_VARIANT} ${CUDA_TAG} (${RELEASE_TAG#v}) — ${GPU_TUNED_HW_LABEL} wheel"

echo "Release ${RELEASE_TAG} (PyTorch ${BASE_VERSION}, packaged at ${PACKAGED_COMMIT}):"

FAILED=0
# This repo's own gate, beside the common ones: the test log is of THIS built wheel, not only newer than it.
if [[ -f "${BUILT_WHEEL}" && -f "${TEST_LOG}" ]]; then
    if [[ "$(sed -n 's/^wheel:.*sha256 //p' "${TEST_LOG}" | head -1)" == "$(sha256sum "${BUILT_WHEEL}" | awk '{print $1}')" ]]; then
        echo "  ok:   the test log tested this wheel"
    else
        echo "  FAIL: ${TEST_LOG} tested a different wheel than ${BUILT_WHEEL}" >&2
        FAILED=1
    fi
fi

gpu_tuned_release_gates tag="${RELEASE_TAG}" variant="${GPU_TUNED_VARIANT}" cuda="${CUDA_TAG}" info="${INFO}" \
    built="${BUILT_WHEEL}" test_log="${TEST_LOG}" \
    test_pass='^=== Pre-package test summary: passed ===$' test_script=pre_package_test.sh \
    tarball="${WHEEL}" smoke_log="${POST_LOG}" smoke_script=post_package_test.sh \
    smoke_pass='=== Post-package test summary: passed ===' notes="${RELEASE_NOTES_FILE}" packaged="${PACKAGED_COMMIT}" \
    || FAILED=1

if [[ ${FAILED} -ne 0 ]]; then
    echo "" >&2
    echo "ERROR: a release gate failed; nothing was published (and no ready-marker was written)." >&2
    exit 1
fi

echo ""
gpu_tuned_release_ready "${MARKER}" "zbrad/pytorch" "${RELEASE_TAG}" "${RELEASE_TITLE}" \
    "${RELEASE_NOTES_FILE}" \
    "${WHEEL}#${WHEEL_NAME}" \
    "${WHEEL}.sha256#${WHEEL_NAME}.sha256" \
    "${TEST_LOG}#Pre-package test results (${GPU_TUNED_VARIANT})" \
    "${POST_LOG}#Post-package test results (${GPU_TUNED_VARIANT})" || exit 1

echo "Done."
