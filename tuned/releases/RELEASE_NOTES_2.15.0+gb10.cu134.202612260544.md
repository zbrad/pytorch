# PyTorch 2.15.0 — gb10 cu134 (2.15.0+gb10.cu134.202612260544)

Single-arch wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 202612260544 (UTC date of the tuned commit)
- Built from commit 8419dfc6ff48725cb771addfbde47d102df5b873; tested at 8419dfc6ff48725cb771addfbde47d102df5b873
- Upstream base: upstream/main merge-base 2cce586c7744b4f82386d55742097d4395f23f58
- NCCL: 2.32.3 (v2.32.3-1-27-ga8f6502a), statically linked, from https://github.com/zbrad/nccl/releases/tag/v0.20261018.0-gb10-cu134
- Wheel sha256: 1fbb9b0f618ed6324d885f7cf4259c99ccff2d50868a397feb1e1fe5a9910d38

## Changes since 2.15.0+gb10.cu134.20261112.0

- Same upstream source: v2.15.0 (upstream/main merge-base 2cce586c77, unchanged); upstream has no newer stable release.
- NCCL 2.30.7 (zbrad/nccl v0.20261012.0-gb10-cu134) -> 2.32.3 (v0.20261018.0-gb10-cu134), the newest zbrad/nccl gb10 cu134 release.
- Release label: a UTC build stamp (YYYYMMDDhhmm), replacing the date.sequence form.
- Build tooling: tuned-common a0da67e vendored; test tooling needs pytest>=9.2.0, with two upstream test fixes for
  pytest 9.2 (pytorch/pytorch#202390, #202406).
- Repo hygiene only, nothing built from it: upstream's agent rule and automation files moved to rules_advisory/ and
  advisory_github/, and 10 tracked files that match upstream's own ignore rules moved to ignored_tracked/.
- Test counts unchanged from the 20261112.0 scope: 30418 passed, 119 xfailed, 0 failed after retries.
- Two tests failed once and passed when PyTorch's run_test.py retried them:
  test_autograd TestAutogradDeviceTypeCUDA.test_reentrant_parent_error_on_cpu_cuda (also failed its 2 reruns, then
  passed the single-test retry) and test_cuda TestCuda.test_graph_retain_sync_before_release_records_stream. Other
  test suites were running on the node at the time. Run alone against this wheel afterwards, both passed 20 of 20.

## Tests

Scope (from the attached test log): tuned/test_modules.txt (13 modules) minus tuned/test_skips.txt + verify_abi.sh + nccl_check.sh
Modules: test_cuda test_cuda_primary_ctx test_cuda_trace test_nn test_linalg test_matmul_cuda test_tensor_creation_ops test_torch test_autograd test_reductions test_transformers test_cpp_extensions_jit distributed/test_nccl
Result: === Full test suite summary: tests, verify_abi and nccl_check passed ===

## Install

```
pip install "torch @ https://github.com/zbrad/pytorch/releases/download/v2.15.0+gb10.cu134.202612260544/torch-2.15.0+gb10.cu134.202612260544-cp314-cp314-linux_aarch64.whl"
```
