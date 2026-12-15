# Multi-Operator Backend

The implementation is selected through the top-level `ops.<operator name>`, with `ops` at the same level as `model`. In this document, `my_op` and `other_op` are example names; replace them with registered operator names when in use.

## Configuration

An example configuration is as follows:

```yaml
model:
  model_name_or_path: /path/to/model
ops:
  my_op: ascendc
  other_op: eager
```

`backend` indicates the implementation approach and supports the following categories; the actual selectable implementations of each operator are determined by the registry.

| Backend | Implementation |
| --- | --- |
| `ascendc` | Ascend C implementation |
| `tilelang` | TileLang implementation |
| `tilekernels` | TileKernels operator-library implementation, registered independently of `tilelang` |
| `triton` | Triton implementation |
| `eager` | PyTorch implementation |

The backend name does not accept `cpu`, `npu`, or `cuda`. The device type is used to select an applicable implementation within the same backend and is determined by the input tensors; the dispatcher never moves tensors. Requirements such as dependency packages, device models, input shapes, precision, and differentiability are defined by each concrete implementation.

## Selection Rules

1. The configuration declares operator fields one by one using OpsConfig, with a default value of None; they are validated uniformly in FSDPTurboConfig.__post_init__. When a dict is passed, `ops` and its `config` sub-configuration are converted to OpsConfig and OpsPolicyConfig respectively before validation.
2. Model initialization calls `set_ops_backend_config(config.ops)` to apply the configuration. An explicitly configured backend takes precedence; otherwise, an available backend is selected automatically by default priority.
3. Operators without a configured backend (omitted or null) allow fallback by default; when a backend is explicitly configured, fallback is disabled by default and a RuntimeError is raised if the preferred backend is unavailable. After an explicit backend configuration, only operators in the `ops.config.enable_fallback` list may keep trying other backends, and a ModuleNotFoundError is raised when all are unavailable.
4. Other computation exceptions are raised directly. CPU reference computation can explicitly select eager; when no backend is configured, it automatically falls back to an available implementation.

```yaml
ops:
  sparse_flash_mla: ascendc
  mhc_post: tilekernels
  config:
    enable_fallback: [sparse_flash_mla, mhc_post]
```

The list uses actually registered operator names. Omitting `config` or using an empty list only disables fallback for operators with an explicitly configured backend; invalid backends and invalid lists are rejected during configuration construction, which does not change the dispatch state. `config` uses the OpsPolicyConfig sub-configuration, and the list is read through `ops.config.enable_fallback`. The setter saves OpsConfig directly and clears the cache. Constructing OpsConfig alone does not trigger the validation in FSDPTurboConfig.__post_init__; the training entry point should use the validated top-level configuration.

## Python Usage

The following example assumes that `my_op` has been registered. The training entry point should pass `config.ops` to the model construction process and set the configuration at model initialization:

```python
from fsdp_turbo.ops import set_ops_backend_config

# In model initialization, args.ops comes from the training configuration.
set_ops_backend_config(args.ops)
```

You can also set the configuration directly and then call through the semantic entry of the operator:

```python
import torch
from fsdp_turbo.ops import set_ops_backend_config
from fsdp_turbo.ops.my_op import my_op

set_ops_backend_config({"my_op": "eager"})
x = torch.randn(2, 16, requires_grad=True)
y = my_op(x)
y.sum().backward()
```

The setter saves the validated configuration directly without re-validating; the configuration stays read-only after initialization. Each call replaces the process-level configuration entirely and does not merge keys from previous calls; `set_ops_backend_config({})` restores the default priority. Models in the same process share the configuration, with the last setting taking effect. Each training process should be initialized independently, and do not switch the configuration during forward, backward, or checkpoint recomputation.

The semantic entry calls `dispatch_op` internally, so callers do not need to pass backend arguments layer by layer. `get_op("my_op")` returns a lazily dispatched callable that selects the implementation at call time, behaving identically to `dispatch_op`. Operators not yet dispatched through implementation backends are still handled by `legacy_registry`, whose `get_op(name, device_type)` interface remains compatible.

## Dispatch and Cache

The registry has the structure "operator name → backend → device type → function":

```python
{
    "my_op": {
        "triton": {"npu": my_op_triton_npu, "cuda": my_op_triton_cuda},
        "eager": {"*": my_op_eager},
    },
}
```

`_resolve_impl_func` uniformly resolves the device and the implementation. `device_impls` is a "device type → function" mapping used to resolve backend implementations and the cached functions in `_CALLABLE_CACHE`. `"*"` denotes a generic implementation; when the mapping contains only `"*"`, device identification is unnecessary. Otherwise, the resolver first checks whether the first positional argument is a Tensor, then looks for Tensors in the remaining arguments and reads their `device.type`; when there is no Tensor, the current accelerator type is used, falling back to CPU when there is no accelerator. Multiple candidates in one call reuse the device information without triggering device synchronization.

After the first successful execution, the implementation is cached by "operator name → device type → function". Subsequent calls for the same operator and device type execute the cached function directly, without traversing candidates again or retrying previously missing dependencies. If the whole selection process did not depend on the device, the cache key is `"*"`; otherwise, the cache is still located by the current input device. The cache stores only functions — not tensors, outputs, or computation graphs — and every call recomputes with the current inputs.

The candidate order is constructed only on a cache miss or invalidation. Unregistered backends and inapplicable device implementations simply move to the next candidate; control flow is not implemented through raising and catching exceptions.

The cache suits scenarios where the configuration, dependencies, and backend availability stay stable throughout a training run. Both `set_ops_backend_config` (including passing the same configuration) and `register_op` clear the cache. After installing or restoring dependencies mid-run, call the setter again to retry higher-priority backends. When a cached function raises `ModuleNotFoundError`, the cache for that operator is cleared automatically and whether to fall back is decided by the backend configuration and the list; the current call does not re-execute the function that just failed. Other computation errors are raised directly, and a backward failure does not switch implementations.

## Adding New Operators

Organize directories by operator: one directory per operator, with the directory name, the main file name, and the public interface name kept consistent. The main file is responsible for the semantic interface and dispatch, and backend files are responsible for concrete implementations. Add only real implementations; do not create placeholder files:

```text
ops/
  my_op/
    __init__.py
    my_op.py
    my_op_eager.py
    my_op_triton.py
```

A directory exports only one public interface; do not merge multiple operators into the same directory or file. When the implementation interface is split into separate forward and backward parts (such as `my_op_fwd` and `my_op_bwd`), the forward/backward binding can be done in `my_op.py`, the public interface remains `my_op`, and the implementation side keeps the `my_op_fwd`/`my_op_bwd` naming.

The legacy device-dimension scheme (`fsdp_turbo/ops/{cpu,npu,cuda}/`) is frozen: only deletion is allowed — no code may be added or modified. After an operator's new interface lands, delete its implementation in the legacy scheme at the same time.

Register the backend and device scope on the implementation function:

```python
from fsdp_turbo.ops.registry import register_op

@register_op("my_op", "eager")
def my_op_eager(x):
    return x * 2

@register_op("my_op", "triton", devices=("npu",))
def my_op_triton_npu(x):
    # Call the concrete kernel implementation here.
    ...

@register_op("my_op", "triton", devices=("cuda",))
def my_op_triton_cuda(x):
    ...
```

`devices` defines the applicable scope of an implementation; when omitted, it is registered as a generic implementation. One backend can register NPU and CUDA implementations separately; the two implementations are written in the same backend file, and the backend name remains uniformly `triton`.

The main file imports the implementation modules and provides the semantic entry after registration:

```python
import torch
from fsdp_turbo.ops.registry import dispatch_op

from . import my_op_eager, my_op_triton  # noqa: F401

def my_op(x: torch.Tensor) -> torch.Tensor:
    """Run my_op using the configured backend."""
    return dispatch_op("my_op", x)
```

The directory's `__init__.py` exports the semantic entry and integrates it through `ops/__init__.py` to ensure registration completes before configuration validation. All backends should keep the same calling interface, output semantics, and required gradient contracts.

Third-party kernel packages can be imported lazily at execution time. When a module or a required kernel export is missing, raise `ModuleNotFoundError` before computing or modifying inputs, and let the dispatcher handle the fallback. Training implementations should confirm that both forward and backward dependencies are complete before forward; execution errors and backward failures are not used to reselect backends.

Model initialization sets `args.ops`, and forward only calls the semantic entry. Configuration validation automatically recognizes registered operators and legal backend names. Adding implementations requires no changes to the generic dispatcher; the training entry point still needs to pass `ops` to the models that use it.
