# Activation Swapping

Activation swapping (Swap Activation) asynchronously offloads activations to CPU memory during computation and transfers them back during the backward pass, trading PCIe bandwidth for device memory.

## How It Works

FSDPTurbo provides `TensorSwapManager` to manage the asynchronous transfer of activations. After swapping is applied to a specified module, its forward is wrapped:

1. After the forward computation completes, the activations are asynchronously offloaded from the device to the offload backend via `SwapTensor`: the default is Host (pinned CPU memory), and it can also be configured as a remote DRAM memory pool.
2. When the backward computation needs the activation, it is asynchronously transferred back from the offload backend to the device.
3. Multi-stream asynchronous execution overlaps data transfer with computation, reducing the memory peak.

## Configuration

Enable it in the `memory` section of `config.yaml`; the module matching rules are the same as those for recomputation (`recompute_plan`):

```yaml
memory:
  swap_activation: true
  swap_backend: "bigmemory"   # local (default) / bigmemory (remote DRAM pool)
  swap_activation_plan:
    apply_modules:
      - model.layers.{*}
```

| Parameter | Description |
|---|---|
| `swap_activation` | Master switch for activation swapping, Boolean, default `false`; `true` enables activation swapping and `false` disables it |
| `swap_backend` | Offload backend: `local` (default, pinned CPU memory) or `bigmemory` (remote DRAM pool, which also requires configuring the top-level `dram_pool`) |
| `swap_activation_plan.apply_modules` | List of modules to which swapping applies, supporting `model.layers.{*}` hierarchical wildcards. When swapping is enabled, the list must not be empty; otherwise, an error is raised at startup |
| `swap_activation_plan.impl` | `legacy` uses the above `TensorSwapManager`, which is the default; `stash` connects to the shared swap cache through the autograd saved-tensor hook |
| `swap_plan.eviction_policy` | Eviction policy of the shared cache: `fifo` (default), `belady`, or `size_order`; `size_order` preferentially swaps out larger payloads, and for equal sizes it selects by save order |

Once configured, it is applied automatically by the `FSDPTurbo` initialization flow, with no additional code required. When `bigmemory` is selected, see [Remote Memory Pool (Memfabric) Offloading](./memfabric_remote_pool.md) for the `dram_pool` connection parameters, the `region.activation` capacity, and the asynchronous transfer details.

## Remote Offload Backend (bigmemory)

With `swap_backend: "bigmemory"`, activations no longer land in pinned Host memory but are D2G'd directly to persistent blocks of the remote DRAM pool and G2D'd back during the backward pass, with no host relay on the path **:**

Below, D2G/G2D is uniformly used to denote transfers between the device and the remote DRAM pool; the streams in the implementation keep the D2H/H2D naming (such as `d2h_stream` / `h2d_stream`), and the endpoints are described in the D2G/G2D direction.

- Each swap key requests a remote block from the `region.activation` sub-window on first use and then reuses it across iterations; the block capacity is fixed, and if a later batch makes the activation shape larger, an explicit error is raised (the window never silently oversells).
- Non-contiguous / offset views (such as CP sharding) are first copied into contiguous staging in asynchronous mode, and on transfer back the staging is handed to autograd, avoiding G2D on the original view.
- Transfers are executed asynchronously on dedicated D2G/G2D streams (`d2h_stream` / `h2d_stream`) (`dram_pool.async_copy=true`, the default), overlapping with the forward and backward computation; the source tensor is retained until the stream drains, and the endpoint (HBM MR) is released after draining.
- The D2G endpoint is released after the current round of activations drains, and the G2D endpoint is released uniformly at the end of the backward pass (layer 0); activations and the optimizer use separate stores and direction tables, so endpoints are not mistakenly released across the two.
- The per-rank activation sub-window capacity is `region.activation.size // LOCAL_WORLD_SIZE`, rounded down to 2 MB alignment; when the window is exhausted, an error is raised prompting to increase this value.

## Stash Activation Swapping

The `stash` mode supports only `memory.swap_backend: local`; combining it with `bigmemory` raises an error at configuration initialization. Use the `legacy` mode for remote activation offloading.

The `stash` mode reuses the same `SwapManager` and cache as recomputation input swapping and operator replay; resources and eviction policy are configured uniformly by `memory.swap_plan`, and the module scope is configured by `swap_activation_plan.apply_modules`. Resources are validated uniformly at initialization.

All tensors that meet the swapping conditions enter the cache, with no skipping of `put/pop` by size. When `swap_plan.eviction_policy: size_order` is used, the cache selects the handle with the largest payload in bytes from the currently evictable handles and continues to follow the existing soft threshold, capacity limit, and asynchronous transfer flow; non-contiguous tensors are charged by the actual copy window, and quantized tensors are charged by the quantized payload. Small tensors still participate in capacity management and are also evicted as their number grows. This policy does not add or remove save sequence numbers as the tensor stride changes; the prefetch graph still relies on a stable save and first-read order, so dynamic control flow or changes in the deduplication relationship may still degrade prefetch efficiency.

`keep_rate` determines the soft threshold; when it is 0, each save immediately initiates a swap-out, and the size-priority policy can hardly make a difference; to retain small tensors, set a retention ratio greater than 0. For example:

```yaml
memory:
  swap_activation: true
  swap_backend: local
  swap_activation_plan:
    impl: stash
    apply_modules: ["model.layers.{*}"]
  swap_plan:
    capacity_mb: 1024
    keep_rate: 0.5
    eviction_policy: size_order
```

This policy also applies to the recomputation inputs and operator replay payloads in the shared cache. The capacity covers only the payload held by the cache; external references, quantization metadata, and tensors already restored and handed to consumers still do not constitute a hard upper limit on the model's total memory.

`SwapCache.put_shared()` deduplicates by storage, device, dtype, offset, shape, stride, version, and conjugate/negative flags, and `restore_shared()` restores a tensor only on the first read while subsequent reads reuse the restored result and wait for readiness events on the corresponding streams. Different ActStashHooks can share saved values as long as they use the same cache. This interface is used only for unquantized tensors; recomputation input swapping also uses the shared interface through ActStashHooks, while operator replay continues to use the original one-shot `put/pop` interface.

The deduplication index uses weak references, and the shared handle is held by consumers; after the last consumer releases it, the restored tensor can be reclaimed. The restored result does not count toward the cache capacity; ActStashHooks is responsible for excluding parameters and unsupported tensors, and limits consumers that have been submitted but not yet completed through the restore budget of the backward node. Retained computation graphs still retain the restored tensors.

The restore budget uses the common utility `InflightQueue` and shares the queue implementation with FSDP communication throttling. The queue first queries completion events and blocks the host to wait for earlier consumers to complete only when the budget is insufficient; `event.wait()` constrains only subsequent execution on the device streams and does not limit the CPU from continuing to allocate memory and submit tasks, so it cannot directly replace the host synchronization here. The stream dependencies for data transfer and memory reuse still use device-side event waits.

The allocation stream of H2D restored tensors is owned by the cache. ActStashHooks registers shared handles by backward node and consuming stream, records completion events for each consuming stream in the node's post-hook, makes the allocation stream wait for that event through `SwapCache.finish_shared_consumer()`, and then releases the corresponding reference, avoiding reliance on `record_stream` for deferred reclamation on this path. Data readiness events are still used to ensure that H2D has completed before each consumer reads; consumption completion events protect subsequent memory reuse without blocking the CPU per node. Lifecycle tracking does not depend on the capacity limit and is still performed even if the capacity is unbounded. If an exception prevents the post-hook from running, node state reclamation records the event on the original consuming stream and establishes the same release dependency.

When the original storage is returned directly, the save stream is not necessarily the allocation stream, so `record_stream` protection is retained. Direct reads without an active backward node also retain this protection; other users can use the H2D event management path only if they register the lifecycle through `restore_shared(register_consumer=...)`, report completion events after all reads are submitted, and keep the shared handle alive until the synchronization dependency is established. This path may reduce the nondeterminism of memory reuse, but the synchronization position also affects the overlap of computation and transfer, so the memory and throughput gains need to be verified on the target device.

`BaseTrainer` calls `FSDPTurbo.on_step_end()` after each optimizer update and gradient clearing to end the current iteration of the shared cache. A custom training loop must also call this method once after all backward computations are complete; cache clearing invalidates shared handles, and retained computation graphs must not cross this clearing boundary.

## Swapping Recomputation Boundary Inputs

Swap the checkpoint boundary inputs specified by `recompute_plan.apply_modules` through `memory.recompute_plan.swap_inputs`. For a configuration example, see [activation recomputation](./recompute.md).

## Applicable Scenarios

- Long-sequence training (activations account for a high proportion of memory usage)
- Large batch size scenarios
- Scenarios with tight memory that need to further compress activation memory

## Notes

- When `stash` is used, the source tensor or a view sharing its storage must not be modified in place before the autograd consumers of all saved tensors finish; even if the D2H transfer has completed, the cache may still return the source storage.
- Swapping introduces PCIe/network data transfer overhead; ensure that computation and transfer overlap effectively; otherwise, throughput may decrease.
- It is recommended to enable it only on modules with high activation memory usage (such as decoder layers).
- It can be combined with other memory optimization techniques such as recomputation and CPU Offload.
- When the `bigmemory` backend is used, remote blocks persistently occupy the window across iterations: the requested amount is approximately "number of keys participating in swapping × maximum activation per key", so `dram_pool.region.activation.size` should be configured accordingly; `dram_pool.enabled=true` must also be enabled, and `dram_pool.async_copy=true` is supported only with `data_op_type=DEVICE_RDMA`.
- Do not mix the local and remote backends in the same process: `swap_backend` is a process-level choice, and all swap contexts share the same backend.
