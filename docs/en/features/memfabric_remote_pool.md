# Remote Memory Pool (Memfabric) Offloading

## Background and Motivation

During large-model training, <strong>HBM (device memory) is the most valuable resource</strong> and often becomes the primary bottleneck determining whether ultra-large models can be trained. To address this, FSDPTurbo provides a memory offloading mechanism based on <strong>device -> host swapping</strong>: part of the data (such as activations and optimizer states) is temporarily moved to the host side, trading data transfer bandwidth for device memory capacity, thereby supporting device memory requirements that exceed the HBM of a single device. This mechanism is [Activation Swapping](./swap_activation.md) and [Optimizer State Swapping](./swap_optimizer.md).

However, using only <strong>local DRAM (host memory)</strong> is still insufficient in some ultra-large-model scenarios: the physical DRAM capacity of a single node is limited, and the larger the node and the model, the tighter the host-side offload space becomes.

Meanwhile, clusters usually also deploy <strong>dedicated pure-DRAM memory pools</strong> (independent of the training cluster nodes, rather than the training nodes' own host memory), which are a type of abundant and currently idle resource. Connecting such a remote DRAM pool into the offload path through memory pool middleware is equivalent to <strong>extending the capacity of the local DRAM pool</strong>, thereby:

- Allowing data (activations) to be offloaded to local DRAM.
- Allowing optimizer states and other data to be offloaded to remote DRAM.
- On this basis, supporting the training of ultra-large-scale models and fully utilizing the idle pure-DRAM pool resources.

This feature integrates <strong>Memfabric (the memfabric ralloc remote memory pool SDK)</strong> to connect such an <strong>independent pure-DRAM remote memory pool</strong> into the offload paths of activations and optimizer states, providing both with the new backend of a "remote DRAM pool". It can coexist with local DRAM pool offloading, thereby extending the offload capacity in a sense.

## Feature Design

### Three Offloading Branches

There are mainly three offloading branches in the current code:

| Branch | Offload Object | Description |
|---|---|---|
| <strong>Activation offloading</strong> | Activations / hidden_state | [Activation Swapping](./swap_activation.md), `memory.swap_activation` |
| <strong>Optimizer offloading</strong> | Optimizer states (exp_avg, etc.) | [Optimizer State Swapping](./swap_optimizer.md), `optimizer_type: AdamWSwap` |
| <strong>`fsdp_plan.cpu_offload`</strong> | Parameters + gradients + optimizer states | Native FSDP2 CPU Offload |

The Memfabric remote memory pool introduced this time adapts the <strong>first two branches (activations and optimizer)</strong>, adding a `backend` parameter to both and retaining extensibility. The `fsdp_plan.cpu_offload` branch is <strong>not</strong> adapted.

> [!NOTE]
> <strong>Why `fsdp_plan.cpu_offload` is not adapted</strong>: the parameters/gradients/optimizer states of this branch <strong>hardly use HBM during computation</strong>, and its computation is almost entirely done on local DRAM. Remote DRAM (Memfabric) provides D2G/G2D data transfer capability and cannot host local CPU computation. Therefore, this branch cannot naturally migrate to the remote memory pool and keeps its original local DRAM path unchanged.

### Comparison of the Old and New Allocation Models

Before integrating Memfabric, activations and the optimizer each maintained an <strong>independent</strong> offload store: activations used pool 0 and the optimizer used pool 1, each expanding its own window to the remote side on demand. This "one business one pool, expand on demand" model causes a large number of 2MB-aligned fragments, scattered memory requests, and poor reusability.

After integration, it is refactored into a <strong>"shared single pool + window partitioning"</strong> memory allocation model:

- Each training rank creates only one shared ralloc memory pool (`pool_id = 0`), and all businesses reuse the same pool handle.
- Before training, <strong>one whole per-rank contiguous window is reserved</strong> at once, with a capacity of `total_alloc_size // LOCAL_WORLD_SIZE`.
- Each business (activation / optimizer) then <strong>carves out its own sub-window</strong> from within the window according to the region layout; `RemoteStore` provides the underlying window primitives, which the high-level backends expose to businesses.

### Strongly Encapsulated Layered Interfaces

The new `memfabric_adapter` adds <strong>business-oriented high-level backends</strong> on top of the underlying `RemoteStore`, so that feature code no longer directly touches any remote memory details:

- `ActivationBackend`: the remote offload backend for activations.
- `OptimizerStateBackend`: the remote offload backend for optimizer states.
- The two are constructed respectively by `get_activation_backend()` / `get_optimizer_backend()`, which carve out the `RemoteStore` of the corresponding region from the shared window owner.

These backends <strong>handle all remote details themselves</strong>: lazy per-key allocation and reuse of persistent blocks, submission of asynchronous copies and stream ordering, registration/reference counting/release of HBM endpoints (MR), and the lifetime of source tensor storage. Feature code is only responsible for deciding <strong>when to transfer</strong> and <strong>when it is safe to reclaim</strong>, and no longer directly operates GVA, `RemoteBlock`, `RegToken`, streams, or the MR registry. Correspondingly, `RemoteStore` / `RemoteBlock` / `RegToken` are no longer the public interfaces of the adapter layer, but implementation details used only inside the adapter layer.

### Memory Request Flow and Allocation Logic

The core design of this feature is a <strong>"reserve first, then allocate internally"</strong> flow, that is: <strong>early in training, the whole remote window is reserved (occupied) and the GVA base address is fixed; afterwards, windows are sequentially partitioned from inside by business (bump allocation)</strong>. This design ensures that GVA addresses are visible across the world, with isolated layouts per rank and no fragmentation.

1. <strong>Singleton window owner pre-reservation (during trainer initialization)</strong>

   In `trainer.setup()`, <strong>before model loading / optimizer construction</strong>, a singleton window owner is created first (`init_window_owner`):

   ```text
   dist.barrier()
   init_window_owner(dram_pool_cfg)   # reserve the per-rank window once
   dist.barrier()
   ```

   `DramWindowPool` performs the "reservation" there:

   - `DramPoolConfig.region_offsets(local_world_size)` calculates the offset `(offset, per_rank_size)` of each business sub-window within the window.
   - The per-rank window size = `total_alloc_size // local_world_size` (with capacity validation against `max_dram_size`).
   - <strong>The underlying `RallocPool.allocate(window_size)` is called only once</strong> to reserve the whole window and obtain a stable GVA base address `window_base`;
   - `ralloc.initialize` is a global collective operation, so a `barrier` is used to ensure that the windows of all ranks are placed in position before any rank continues building.

   This "reserve first" step is placed <strong>before model/optimizer construction</strong> because the GVA base address must be fixed and globally visible across the world first, so that subsequent businesses can reference it stably.

2. <strong>Internal allocation by region (during business construction)</strong>

   When each business actually runs, it "carves a sub-window" from the shared window via `get_region_store(name)`:

   - Activations (`fsdp_turbo.py`): call `get_activation_backend()`, which internally calls `owner.get_region_store("activation")`;
   - Optimizer (`factories/__init__.py`): call `get_optimizer_backend()`, which internally calls `owner.get_region_store("optimizer")`.

   `get_region_store` returns a `RemoteStore` pointing to the sub-window `(window_base + offset, per_rank_size)`. This store does <strong>not own</strong> the shared pool (`owns_pool=False`); only the shared pool owner is responsible for the unified release. It is then wrapped by `ActivationBackend` / `OptimizerStateBackend` into business backends.

3. <strong>Bump allocation within the window (at runtime)</strong>

   Internally, `RemoteStore` is a <strong>window-mode (windowed-only)</strong> bump allocator:

   - `set_window(base, nbytes)` must be called first to point to the reserved sub-window;
   - Each `alloc_block(nbytes)` sequentially partitions from `_window_cursor`, with `gva = window_base + offset + cursor`; exceeding the limit directly raises an error;
   - Sub-blocks are <strong>no longer 2MB-aligned block by block</strong> (alignment happens only once at the window-level allocate), hence <strong>zero fragmentation</strong> and no waste at all;
   - Data is always located and transferred by the <strong>GVA address of the block (RemoteBlock)</strong>, and `offload_into` / `load_into` / `load_batch_into` directly perform single-step D2G/G2D with <strong>zero host relay</strong>.

   The above bump allocation and block handles are transparently used by the high-level backends when they call `alloc_block` and the transfer methods, and business code no longer directly holds `RemoteBlock`.

### Transfer Execution Model: Synchronous and Asynchronous

The underlying `RemoteStore` supports two transfer modes, selected by `dram_pool.async_copy` (default `true`):

| Mode | Underlying Call | Semantics |
|---|---|---|
| Synchronous (`async_copy: false`) | `copy_data` / `copy_data_batch` | The transfer completes within the calling thread; data is ready upon return; `batch_copy` determines whether multiple blocks are aggregated into one call |
| Asynchronous (`async_copy: true`) | `device_copy_batch`, enqueued to a dedicated stream | The return only means enqueued; data readiness is guaranteed by the stream/event bound to the backend; multiple blocks are always aggregated into one call |

Constraints of the asynchronous mode:

- <strong>Only `data_op_type: DEVICE_RDMA` is supported</strong>. When creating the pool, the `DEVICE_SCHEDULE` flag is automatically appended, and a non-zero HBM metadata window is required: when `max_hbm_size = 0`, 1GiB is automatically used.
- The activation backend executes on two dedicated streams, `d2h_stream` / `h2d_stream`: before D2H is enqueued, `d2h_stream.wait_stream(current_stream)` avoids reading data not yet produced by the compute stream; H2D is ordered with backward computation through the backend's `wait_event` / `wait_stream`.
- The optimizer backend executes on `swap_to_host_stream` / `swap_to_device_stream`: before D2H, an update-completion event is recorded on the compute stream and the host stream orders via `wait_event`; H2D and AdamW computation are ping-pong overlapped through block-level events.
- The registration of transfer endpoints (HBM-side MR) must outlive the asynchronous copies. Therefore, the asynchronous path <strong>always registers endpoints</strong> and releases them only after the caller confirms that the stream is drained; `register_buffers` only controls whether the synchronous path pre-registers. The lifecycle of endpoints and streams is entirely managed by the high-level backends, transparent to businesses.

### Endpoint Registration and Token Lifecycle

In the asynchronous mode, each transfer takes "register endpoint → enqueue copy → release endpoint after draining" as one lifecycle, and the same HBM address may be referenced by multiple businesses and multiple batches at the same time:

- Each registration generates a `RegToken(addr, gva, nbytes, direction, seq)`, where `seq` uniquely identifies repeated registrations of the same `(addr, gva)`;
- `RallocPool` maintains a pool-level reference count table: `ralloc.register` is called when an address is registered for the first time, and only tokens are added afterwards; `unregister` is called only when the last token is released.
- On release, whether the token still belongs to that address is validated; duplicate release or cross-store mixing directly raises an error, preventing endpoints still in use from being deregistered early.
- A direction switch (the same storage first serving as a G2D target and then as a D2G source) does not re-register; it only migrates the token to the new direction, and the release path of the new direction is responsible for the final release.

The above flow is fully encapsulated inside `RemoteStore`; the business side only needs to trigger release at its own boundaries through the high-level backends' `drain_offloads()` / `drain_loads()`. Activations and the optimizer each hold <strong>independent stores and direction tables</strong>, so draining/releasing one side does not accidentally affect the other side's registrations.

### Multi-rank Parallel Semantics

- <strong>One shared pool per process</strong>: each training process creates only one pool handle with `pool_id = 0`, reused by all businesses; remote windows are uniformly addressed by the ralloc world, and GVA is globally visible.
- <strong>One independent window per rank</strong>: each training rank reserves its own per-rank window, without cross-process conflicts.
- <strong>Device binding</strong>: the window owner is bound by default to the NPU device id of the current process (taken from `LOCAL_RANK`), ensuring that each rank's ralloc session is anchored to its own device; it can be explicitly overridden with `dram_pool.device_id` (`0` means automatically taking `LOCAL_RANK`).
- <strong>Window capacity</strong>: the per-rank window = `total_alloc_size // LOCAL_WORLD_SIZE` (2MB-aligned upward again at the underlying `allocate`), and does not exceed the single-contributor capacity `max_dram_size`; each region's per-rank sub-window = `region.size // LOCAL_WORLD_SIZE`, 2MB-aligned <strong>downward</strong>, with offsets accumulated in configuration order.
- <strong>Global collective initialization</strong>: `ralloc.initialize` is a process-wide global operation; a module-level singleton and `refcount` ensure that it is initialized/exited only once; `barrier` ensures ordered placement of multi-rank windows.

### Code Structure

The newly introduced Memfabric adaptation code is located in `fsdp_turbo/memory/memfabric_adapter/` and layered by responsibility:

| File | Responsibility |
|---|---|
| `config.py` | Configuration structures `DramPoolConfig` / `DramRegionConfig`: business region (activation/optimizer) layout, capacity validation, and offset calculation; <strong>does not depend on memfabric imports</strong> and can be parsed independently |
| `__init__.py` | `RallocPool`: the low-level wrapper of the memfabric ralloc SDK (`initialize`/`create`/`extend_remote_mem`/synchronous and asynchronous copy/`mr_acquire`/`mr_release`/release), including 2MB alignment, process-level environment refcount, and pool-level MR reference counting; it also uniformly exports the high-level backends and the window owner |
| `remote_store.py` | `RemoteStore` / `RemoteBlock` / `RegToken`: bump allocation, synchronous or asynchronous transfer, and endpoint token release in window mode; <strong>private inside the adapter layer</strong>, and business code does not directly reference them |
| `window_owner.py` | `DramWindowPool` + singleton `init_window_owner` / `get_window_owner`: reservation of the shared single-pool window and region-based partitioning |
| `offload.py` | `ActivationBackend` / `OptimizerStateBackend`: business-level high-level backends encapsulating persistent blocks, asynchronous stream ordering, endpoint lifecycle, and source tensor lifetime; the factory functions `get_activation_backend()` / `get_optimizer_backend()` carve out the corresponding region from the window owner |

<strong>Layering relationship</strong>: `DramPoolConfig` (configuration) → `RallocPool` (SDK wrapper) → `RemoteStore` (window and transfer primitives, internal to the adapter layer) → `ActivationBackend` / `OptimizerStateBackend` (business backends) → activation/optimizer feature code. `DramPoolConfig.make_pool()` maps the configuration to an underlying `RallocPool` handle; `get_*_backend()` maps the window owner to business backends.

### Remote Offloading Paths for Activations and Optimizer States

- <strong>Activations (Swap Activation)</strong>

  - Each swap key lazily requests a remote block (cached by `ActivationBackend._block_for`), and the block is <strong>persistently reused</strong> in subsequent iterations instead of being reallocated in every forward pass;
  - The block capacity is determined at first use: an explicit error is raised when a later batch makes the tensor larger (activation shapes should not grow between iterations); when the tail batch shrinks, the prefix view of the same block is reused.
  - `offload(key, tensor)` performs D2G: in the asynchronous mode, non-contiguous/offset views (such as CP splits) are first copied into contiguous staging, and the staging is retained until D2H is drained;
  - `reload(key, tensor)` / `prefetch_reload(...)` performs G2D: in the asynchronous mode, non-contiguous views are transferred back to contiguous staging, and the staging is returned as the autograd result, avoiding G2D into the original view;
  - `wait_loads_ready()` makes the compute stream wait for the prefetched G2D to land; `drain_offloads()` releases D2H endpoints after the activations are drained, and `drain_loads()` uniformly releases H2D endpoints at the end of backward (layer 0), avoiding endpoint conflicts when the same address is reused by the optimizer step.

- <strong>Optimizer States (Swap Optimizer)</strong>

  - At construction, one persistent remote block is requested for each `param × state key`; the initial zero states are written with one aggregated D2G, and in the asynchronous mode the source tensors are released only after draining.
  - `offload_states(pairs)` aggregates D2G by block/prefetched sub-batch, and after the update, the same aggregated D2G is used to write back by block;
  - `load_states(pairs)` first restores the device storage, then restores the states in batch with one aggregated G2D;
  - Asynchronous D2H source tensors are retained for at most the duration of one block (`drain_offloads()` drains the previous block before the next block submits D2H); at the block tail, `release_offload_sources()` can release the storage early and defer endpoint release, and then `drain_loads()` uniformly reclaims them once it is safe.
  - Backward prefetch shares the same block/sub-batch event scheduling as the local path, except that the transfer target changes from pinned host to remote blocks;
  - Semi-resident parameters and 0-numel shards do not request remote blocks.

- <strong>Capacity planning</strong>

  `region.activation.size` / `region.optimizer.size` must cover the peak of remote blocks alive in each of them at the same time: activations are approximately "the number of keys involved in swapping × the maximum activation of a single key", and the optimizer is approximately "the total bytes of the states involved in swapping". When the window is exhausted, an error is raised with a hint to enlarge the corresponding region, without silently overwriting.

### Backend Extensibility

Both the activation and optimizer offloading branches inject the offload backend through the `backend` parameter:

- <strong>Activations</strong>: in `TensorSwapManager` / `SwapTensor`, `backend=None` follows the original local pin_memory path; when `backend` is a non-empty high-level backend (`ActivationBackend`), `async_d2h` / `async_h2d` directly call the backend's `offload` / `reload`, and feature code no longer holds block handles or manages endpoints.
- <strong>Optimizer</strong>: in `SwapOptimizerOperate`, `backend=None` keeps the original local pin_memory; when non-empty (`OptimizerStateBackend`), states land directly in remote blocks and are transferred in aggregated batches via `offload_states` / `load_states`.

The `backend` parameterization means that when a new offload object is added in the future, you only need to implement a corresponding backend class (managing the persistent blocks, streams, and endpoint lifecycle yourself) and call its high-level methods in the feature code to reuse the remote memory pool, without modifying low-level adaptations such as `RemoteStore` / `RallocPool`. Asynchronous backends require businesses to bind the D2H/H2D streams to the backend via `set_streams()` and call `drain_offloads()` / `drain_loads()` / `release_offload_sources()` at appropriate boundaries. Note that the `set_streams` parameter orders of the two backends differ: `ActivationBackend.set_streams(d2h_stream, h2d_stream)`, and `OptimizerStateBackend.set_streams(h2d_stream, d2h_stream)`.

## Configuration

### Prerequisites

- `memfabric_hybrid` is installed (enabling bigmemory without it raises an `ImportError`).
- The Memfabric `server` and `contributor` (the DRAM-provider daemon processes) are started, with `store_url` / `world_size` / `rpc_port_base` consistent with the training configuration.
- `data_op_type` matches the hardware; the asynchronous mode requires `DEVICE_RDMA` and specifies the device NIC port via `nic`.

### Configuration Example

Add a `dram_pool` section to `config.yaml` and enable the bigmemory backend on the corresponding businesses:

```yaml
dram_pool:
  enabled: true
  backend: "bigmemory"  # supported backends: bigmemory(memfabric)
  store_url: "tcp://127.0.0.1:8587" # ip:port must be consistent with the server
  world_size: 6 # Total world members (training(4) + contributor(2)); must match contributor --world
  data_op_type: "DEVICE_RDMA"  # DEVICE_RDMA(Atlas A2 training products), HOST_URMA(Ascend 950PR&950DT products)
  nic: "tcp://127.0.0.1:10005" # ip auto fetch, port must be consistent with the server
  max_dram_size: 214748364800  # DRAM pool size for one contributor (200GB, configurable) && single_rank_max_window
  max_hbm_size: 0  # HBM metadata window (2MB aligned); 0 auto-selects 1GiB for async DEVICE_RDMA
  total_alloc_size: 429496729600 # DRAM pool size for sum of training ranks (400GB, configurable)
  # Per-business layout inside each rank's reserved window. Absolute semantics,
  # sub-windows laid out in this order (offset accumulates). sum(region.size)
  # must be <= total_alloc_size.
  region: # Support type: activation, optimizer
    activation:
      size: 107374182400   # 100GB aggregate for the activation business
    optimizer:
      size: 322122547200   # 300GB aggregate for the optimizer business
  enable_56bits_gva: false  # false(Atlas A2 training products, Atlas A3 training products), true(Ascend 950PR&950DT products)
  register_buffers: true  # Sync path only: whether to pre-register before transfer; the async path always registers
  batch_copy: true  # Sync path: aggregate multiple blocks; the async path always transfers in batches
  async_copy: true  # Async device_copy_batch; currently available only for DEVICE_RDMA

memory:
  swap_activation: true
  swap_backend: "bigmemory"      # Activation offload backend
  swap_activation_plan:
    apply_modules:
      - model.layers.{*}

optimizer:
  optimizer_type: "AdamWSwap"
  backend: "bigmemory"           # Optimizer state offload backend
  lr: 3.0e-4
```

| Parameter | Description |
|---|---|
| `dram_pool.enabled` | Master switch of the remote memory pool |
| `dram_pool.backend` | `bigmemory` (remote ralloc); `local` means not using the remote pool and must be paired with `enabled=false` |
| `dram_pool.store_url` | Address of the control-plane config store, consistent with the Memfabric `server` and `contributor` |
| `dram_pool.world_size` | Number of all world members (training + contributor), which must match the contributor `--world`; the upper limit of window capacity, with members dynamically joining/leaving through dynamic world |
| `dram_pool.device_id` | Logical device id bound to the pool; `0` (default) means automatically taking this process's `LOCAL_RANK` |
| `dram_pool.max_dram_size` | DRAM capacity provided by a single contributor (also the maximum window a single rank can reserve), which must be greater than or equal to the per-rank window |
| `dram_pool.max_hbm_size` | Size of the HBM metadata window, in bytes, 2MB-aligned; the default `0` means not used; when `async_copy=true` and `data_op_type=DEVICE_RDMA`, this value automatically becomes 1GiB |
| `dram_pool.total_alloc_size` | Total DRAM pool size of all training ranks, divided equally among ranks as `total_alloc_size // LOCAL_WORLD_SIZE` |
| `dram_pool.region.*` | Sub-windows partitioned by business; keys are only `activation` / `optimizer`, and `size` is the world total; the per-rank sub-window is 2MB-aligned downward by `size // LOCAL_WORLD_SIZE` |
| `dram_pool.data_op_type` | Data operation type: `HOST_RDMA` / `HOST_TCP` / `HOST_URMA` / `HOST_SHM` / `SDMA` / `DEVICE_RDMA` |
| `dram_pool.nic` | Device NIC port required by `DEVICE_RDMA`, `tcp://<ip>:<port>` |
| `dram_pool.enable_56bits_gva` | Switch for the large address space (set to `true` when the total address space is `>32TB`); must be `true` for `HOST_URMA` |
| `dram_pool.register_buffers` | Sync path: whether to pre-register local buffers by calling ralloc register before transfer; the async path always registers endpoints |
| `dram_pool.batch_copy` | Sync path: whether multiple blocks are aggregated with `copy_data_batch` (vs. copying one by one); the async path always uses `device_copy_batch` |
| `dram_pool.async_copy` | Whether to use asynchronous `device_copy_batch` (default `true`); available only when `data_op_type=DEVICE_RDMA` |
| `memory.swap_backend` | Activation offload backend, `bigmemory` or `local` |
| `optimizer.backend` | Optimizer state offload backend, `bigmemory` or `local` |

### Configuration Constraints

- When `dram_pool.enabled=true`, `backend='bigmemory'` must be set, and at least one business must enable bigmemory offloading; conversely, when the pool is not enabled, no business may request the `bigmemory` backend (otherwise an error is raised).
- `max_dram_size` / `total_alloc_size` / `max_hbm_size` / each `region.*.size` must be <strong>2MB-aligned</strong>.
- `sum(region.*.size)` must be `<= total_alloc_size`; if it is smaller, a warning is raised, and the surplus window portion will not be used by businesses.
- The per-rank window `total_alloc_size // LOCAL_WORLD_SIZE` must be `<= max_dram_size`.
- The keys of `region` support only `activation` and `optimizer`.
- <strong>`DEVICE_RDMA` requires configuring `nic`</strong>; `HOST_URMA` requires `enable_56bits_gva=true`.
- <strong>`async_copy=true` supports only `data_op_type=DEVICE_RDMA`</strong>; in this case, `max_hbm_size=0` automatically supplements 1GiB and appends `DEVICE_SCHEDULE` when creating the pool. For other `data_op_type` values, explicitly set `async_copy=false`.
- Ensure that `store_url`, `world_size`, `data_op_type`, `nic`, `rpc_port_base`, etc. on the Memfabric `server`/`contributor` side are consistent with this configuration.

## Applicable Scenarios

- Scenarios where the local DRAM capacity of a single node is insufficient to support the offloading requirements of ultra-large models: extend the offload capacity with an independent pure-DRAM remote memory pool.
- Scenarios with an extremely large training scale, severely limited device memory (HBM), and the need to offload both activations and optimizer states.
- Scenarios that need to fully utilize idle pure-DRAM memory pool resources to pursue a higher training scale ceiling.

## Notes

- Remote transfer (D2G/G2D) introduces additional network/memory bandwidth overhead compared with local `pin_memory`; ensure that it effectively overlaps with computation, otherwise throughput may decrease. Prefer keeping `async_copy=true` so that transfer overlaps with computation/backward.
- In the asynchronous path, source tensors must stay alive until the corresponding stream is drained; the backend ensures safety through "retaining source tensors + `record_stream` + deferred endpoint release". For custom integration, do not call `resize_`/release the source storage early.
- Remote blocks are <strong>persistent blocks</strong>: activations are reused by swap key and the optimizer by `param × state key`, and windows are not returned during training. Window exhaustion raises an explicit error; enlarge the corresponding `region.*.size` or reduce the modules/parameters involved in swapping.
- `region.*.size` is the <strong>world total</strong>, not a single-rank capacity; the sub-window actually available to a single rank is it divided by `LOCAL_WORLD_SIZE` and then 2MB-aligned downward.
- The capacity of each rank's window is constrained by a single contributor's `max_dram_size`, and the per-rank reservation cannot exceed it.
- Ensure that `store_url`, `world_size`, `data_op_type`, `rpc_port_base`, etc. on the Memfabric `server`/`contributor` side are consistent with this configuration; otherwise, `ralloc.initialize`/requests may fail.
- Business branches without bigmemory enabled (`backend` kept as `local`) automatically fall back to the original local `pin_memory` offloading path, with behavior unchanged.
- All businesses in the same process share one pool: do not release the pool by closing a single business's store; the pool is uniformly released by `DramWindowPool`.
