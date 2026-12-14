# PyTorch 2.15.0 — gb10 cu134 (2.15.0+gb10.cu134.20261214.0)

Single-arch wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Release label: 20261214.0 (UTC date of the tuned commit)
- Built from commit def59330cff87d905864d0cfb365ba3cbf9a57ba; tested at def59330cff87d905864d0cfb365ba3cbf9a57ba
- Upstream base: upstream/main merge-base 2cce586c7744b4f82386d55742097d4395f23f58
- NCCL: 2.32.3 (v2.32.3-1-27-ga8f6502a), statically linked, from https://github.com/zbrad/nccl/releases/tag/v0.20261018.0-gb10-cu134
- Wheel sha256: 5c0fe51277ed53c32717d6381ce73966759f32278e30981f100fd6bc803d84bb

## Changes since 2.15.0+gb10.cu134.20261112.0

- Same upstream source: v2.15.0 (upstream/main merge-base 2cce586c77, unchanged); upstream has no newer stable release.
- NCCL 2.30.7 (zbrad/nccl v0.20261012.0-gb10-cu134) -> 2.32.3 (v0.20261018.0-gb10-cu134), the newest zbrad/nccl gb10 cu134 release.
- Build tooling: tuned-common 113d2ce vendored (was c483873): the shell gates now run on the shared Python package.
- Test counts unchanged from 20261112.0: 30418 passed, 0 failed, 11151 skipped, 119 xfailed.

## Tests

Scope (from the attached test log): tuned/test_modules.txt (13 modules) minus tuned/test_skips.txt + verify_abi.sh + nccl_check.sh
Modules: test_cuda test_cuda_primary_ctx test_cuda_trace test_nn test_linalg test_matmul_cuda test_tensor_creation_ops test_torch test_autograd test_reductions test_transformers test_cpp_extensions_jit distributed/test_nccl
Result: === Full test suite summary: tests, verify_abi and nccl_check passed ===

## Install

```
pip install "torch @ https://github.com/zbrad/pytorch/releases/download/v2.15.0+gb10.cu134.20261214.0/torch-2.15.0+gb10.cu134.20261214.0-cp314-cp314-linux_aarch64.whl"
```
