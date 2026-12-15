# TileKernels

## Introduction

TileKernels is a high-performance operator library open-sourced by DeepSeek. It uses technologies such as TileLang to implement compute kernels and provides a Python calling interface. FSDPTurbo uses it as an optional operator backend to replace the corresponding computations in models while preserving the original implementations.

FSDPTurbo selects the corresponding implementations through the top-level `ops.mhc_post: tilekernels` and `ops.sqrtsoftplus_router: tilekernels` settings. `tilelang` remains an independent backend and no longer provides these implementations. The legacy boolean switches for mHC, the standalone TileKernels entry point, and device registration have been removed. Other operators have not been migrated, and models that do not use them are not automatically modified.

The Engram Gate selects its backend through `model.engram_gate_impl` among `eager` (default), `pypto`, and `tilekernels`, independent of the quantization configuration.

<br />

## Environment Configuration

Using TileKernels requires installing TileKernels and tilelang additionally:

- Install tilelang

  ```bash
  git clone --recursive https://github.com/tile-ai/tilelang.git
  cd tilelang
  USE_CUDA=OFF USE_ROCM=OFF USE_ASCEND=ON python -m pip install -v .
  ```

- Install tilekernels

  ```bash
  git clone --recursive https://github.com/deepseek-ai/TileKernels.git
  cd tilekernels
  # python>=3.12
  python -m pip install -v -e .

  # python<3.12
  python -m pip install --ignore-requires-python -v -e .
  ```

## General Integration Guidelines

New TileKernels implementations are registered in their operator directories following the [Multi-Operator Backend](op_backends.md) convention, using `tilekernels` as the backend name, and no TileKernels-specific boolean switches are added. The top-level `ops` configuration is validated by `FSDPTurboConfig.validate_ops_config` and passed to components through the training entry point, builder, and ModelArgs.

Backend selection is based on the `ops` configuration, default priority, and the device scope of each implementation; historical test shapes are not written into dispatch rules. Missing implementations or dependencies fall back according to the unified rules, and a warning is raised when an explicitly configured backend is unavailable. Input errors, device model restrictions, and kernel execution errors are raised directly. Copies, precision conversions, saved states, and backward passes all count toward the corresponding measurement scope; passing a single operator does not mean whole-model training has been validated.

The mHC and sqrtsoftplus router backends set process-level configuration through `set_ops_backend_config(args.ops)` at model initialization. The builder keeps `model_args.ops` when `ops=None`, and replaces it entirely when a dict is passed. An empty dict, missing operator keys, or `null` values all use the default priority and are not merged with legacy configuration. Within a process, the last setting takes effect, and the configuration remains unchanged during forward, backward, and recomputation. Engram, which has not yet been migrated, still selects its implementation through `engram_gate_impl` during Block construction.

## Operator Usage Guide

Newly added operators append an independent subsection at the end of this section, following the structure of "configuration, execution contract, and performance recommendations".

### mHC post

#### Configuration

Set it in `examples/deepseek_v41/config.yaml`, `config_A5.yaml`, or the `config_tnd.yaml` in use for DeepSeek-V4.1:

```yaml
ops:
  mhc_post: tilekernels
```

Once explicitly configured, TileKernels is tried first without shape-based dispatch; set `eager` to use the PyTorch implementation, or `ascendc` to prefer the CANN implementation. The pre part is controlled by its own `ops.mhc_pre_sinkhorn_premix`; when it is omitted or set to `null`, the default priority applies.

Before calling directly, set the configuration with `set_ops_backend_config({"mhc_post": "tilekernels"})`, then call the interface exported by `from fsdp_turbo.ops.mhc import mhc_post` without passing `backend`. For a CPU reference, change the configuration to `{"mhc_post": "eager"}`. When `tilekernels` is explicitly selected but the device does not support it or a dependency is missing, it still falls back; performance tests must confirm that the target kernel is actually executed.

In Python, use `FSDPTurboConfig(ops={"mhc_post": "tilekernels"})`; the training entry point passes the configuration group to `build_deepseek_v41_model(ops=config.ops, ...)`. See [Multi-Operator Backend](op_backends.md) for a complete example.

DeepSeek-V4.1's native BSND KV-AllGather CP supports the `ascendc` and `eager` backends of mHC; explicitly selecting the TileKernels post is prohibited. Under TND, the post is computed independently per token with compatible interface semantics, but packed training has not been verified. The packed restriction on the fused compressor has been lifted (multi-document TND is supported), while the fused indexer keeps its packed restriction.

#### Operator Inputs

The NPU path requires <term>Ascend 950PR&950DT products</term>, with the following inputs:

| Input       | Shape                                 | Precision |
| ----------- | ------------------------------------ | -------- |
| Sublayer output x | `[batch, seqlength, hidden_size]`    | BF16     |
| Residual     | `[batch, seqlength, 4, hidden_size]` | BF16     |
| Extended weights post | `[batch, seqlength, 4]`       | Converted to FP32 at entry |
| Mixed weights comb | `[batch, seqlength, 4, 4]`     | Converted to FP32 at entry |

All inputs reside on the same device; the adapter handles contiguity and preserves gradients through the conversions. The backward pass is triggered automatically by autograd and returns gradients for the four inputs, with first-order support only. The eager backend is a PyTorch reference and does not represent running TileKernels kernels.

#### Ascend TVM-FFI Temporary Compatibility Patch

This branch keeps the output-allocation workaround for the training pipeline that mixes the CANN pre backward with the TileKernels post. On the first TileKernels mHC post call, before kernel execution, `supports_callee_allocated_outputs` of the Ascend TVM-FFI is set to `False` and the in-process TileLang cache is disabled, to avoid reusing the legacy output ABI. Cython and backends that have already disabled this capability are unaffected.

When the required internal API is missing, the patch is skipped with only a warning, and the output-allocation policy of the installed backend is used. This patch has process-level side effects; start a new process after switching backends. Remove the patch and restore the cache once upstream fixes the issue and mixed-training regression passes. This approach still needs end-to-end validation on the target device and does not mean the root cause of the SIGSEGV has been confirmed or fixed.

#### Performance Recommendations

The following are historical full forward-plus-backward results on <term>Ascend 950PR&950DT products</term>, not re-measured for this refactoring. The measurements used the 4-way residuals described above, contiguous BF16 activations, and FP32 weights; the speedup is computed as "CANN time / TK time".

| batch | seqlength | hidden\_size | Speedup | Recommendation |
| ----- | --------- | ------------ | ------ | ---------------- |
| 1     | 8192      | 4096         | 1.818× | Beneficial; enable after validating in the target environment |
| 1     | 8192      | 5120         | 1.819× | Beneficial; enable after validating in the target environment |
| 1     | 1024      | 4096         | 0.899× | Slower; it is recommended to disable it |
| 1     | 1024      | 5120         | 0.821× | Slower; it is recommended to disable it |
| 1     | 4096      | 4096 / 5120  | 1.6x   | Recommended to enable |

### Engram Gate

Enable it in the DeepSeek-V4.1 configuration:

```yaml
model:
  engram_gate_impl: tilekernels
```

`model.engram_gate_impl` uniformly selects the Engram implementation, defaulting to `eager`:

| Value | Implementation |
| --- | --- |
| `eager` | Native `Engram` |
| `pypto` | Existing `FusedEngram`, using the PyPTO-Pro fused path |
| `tilekernels` | `TileKernelsEngram`, which keeps the original lookup table and WKV projection and replaces only the gate subgraph composed of normalization, correlation, signed-sqrt, sigmoid, mask, and residual update |

`pypto` keeps the existing behavior: it warns and uses the torch reference implementation when the PyPTO-Pro dependency is missing.
`tilekernels` raises a clear error when a dependency is missing and does not switch backends automatically.

The value is validated in `FSDPTurboConfig.__post_init__` and passed to ModelArgs through the example train.py and the builder.
The corresponding class is selected during Block construction. Native KV-AllGather CP requires `engram_gate_impl: eager`.

The legacy `model.use_fused_engram` and `model.tilekernels.engram_gate` have been removed; migrate to this parameter:
Choose `tilekernels` when the legacy TileKernels switch is true; otherwise choose `pypto` when the legacy fused switch is true;
choose `eager` when both legacy switches are disabled.

The NPU path requires Ascend 950, BF16 hidden states/KV, 4-way Hyper-Connection, and a hidden size that is a multiple of 256.
The adapter reduces the fused weight gradients returned by TileKernels and splits them into query/key parameter gradients, with
first-order support only; the CPU registration provides an equivalent torch reference.

### sqrtsoftplus router

#### Configuration

```yaml
ops:
  sqrtsoftplus_router: tilekernels
```

`ops.sqrtsoftplus_router` replaces the legacy `model.tilekernels.tilekernels_sqrtsoftplus_router` boolean switch: set it to `eager` when the original switch was false, and to `tilekernels` when it was true. Omitting it or setting it to `null` selects automatically by the unified priority and does not mean disabled. The example configuration explicitly uses `eager` to keep the original default computation path. Initialization follows the existing `ops` passing chain of ModelArgs; no new boolean field is needed.

The Gate calls the semantic entry `fsdp_turbo.ops.sqrtsoftplus_router.sqrtsoftplus_router` only when `score_func="sqrtsoftplus"`, `norm_topk_prob=True`, and `topk>1`. Other scoring methods, unnormalized routing, and topk=1 keep the original computation path. This operator does not change projection, temperature scaling, EP dispatch, or the `fixed_router` replacement. When binding the native BSND KV-AllGather CP multi-card communication group, the model adapter validates and rejects an explicit selection of the TileKernels router, without adding model-specific restrictions to the generic FSDPTurboConfig; CP configurations should explicitly set `eager` to avoid the default priority selecting an unvalidated fused path.

#### Execution Contract

The input logits are FP32 with shape `[tokens, experts]`, and all inputs reside on the same device. The image bias and the boolean image_mask must be provided as a pair. Compute `sqrt(softplus(logits))` first; the bias participates only in topk selection. Then gather from the bias-free scores, divide by the sum of the selected scores plus `1e-20`, and finally multiply by route_scale. The outputs are FP32 weights and int64 expert indices, in that order; the bias and indices have no gradients.

The TileKernels implementation requires <term>Ascend 950PR&950DT products</term> and `1<topk<=min(32, num_experts)`; it handles contiguity and bias-to-FP32 conversion and supports only first-order gradients of the logits. The eager implementation supports CPU and other PyTorch devices, allowing `1<topk<=num_experts`. Input errors, device model restrictions, and kernel execution errors are raised directly, without shape-based automatic fallback.

Both forward and backward kernels are resolved before forward; missing dependencies fall back according to the rules in [Multi-Operator Backend](op_backends.md), and a backward failure does not switch implementations. When used directly, call `set_ops_backend_config({"sqrtsoftplus_router": "tilekernels"})` first, then the semantic entry; the in-process configuration sharing and lifecycle constraints are the same as for mHC.

#### Performance Recommendations and Validation Scope

No local tests or target-device tests were run for this refactoring. Existing tests have been migrated to the new registration interface, covering eager numerics and gradients, layout conversion, image bias, dependency fallback, and execution-error propagation. A CPU substitute cannot validate the numerics or performance of the real TileKernels kernels. Before enabling, validate routing indices and weights, backward gradients, fixed routing, recomputation, and full training in the target environment, and include copies and conversions in the timing. No speedups were measured in this refactoring.
