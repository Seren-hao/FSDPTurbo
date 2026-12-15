# Context Parallelism

FSDPTurbo supports context parallelism (CP) such as Ulysses and KV-AllGather, sharding the sequence dimension across multiple devices to enable ultra-long sequence training. Kimi K3 also supports KCP and Hybrid P2P; for hybrid models with linear attention (KDA) layers (such as GLM-5.3-Flash), the KDA layers can use KCP, and both types of attention share the same CP domain.

## Configuration

Configure the context parallel degree and function replacements in the `distributed` section:

```yaml
distributed:
  ulysses_parallel_size: 2
  cp_plan:
    ulysses_function_patches:
      - target_functions:
          - transformers.models.qwen3_5.modeling_qwen3_5.eager_attention_forward
        type: full_attention
      - target_functions:
          - transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward
        type: gated_delta_net
    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss
    qsa_cp_query_chunk_size: null
    qsa_sparse_gather: false
```

## Parameter Descriptions

### Top-Level Parameters under distributed

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `ulysses_parallel_size` | `int` | `1` | Ulysses context parallel degree |
| `kcp_parallel_size` | `int` | `1` | KCP state parallel degree; when greater than 1, KDA layers use KCP, and MLA/DSA layers use KV-AllGather with matrix absorption on models that support matrix absorption; otherwise they fall back to Ulysses. It describes the same CP domain as `ulysses_parallel_size`, but the two are mutually exclusive and cannot both be greater than 1 |
| `kv_allgather_parallel_size` | `int` | `1` | KV-AllGather context parallel degree |
| `kda_p2p_parallel_size` | `int` | `1` | KDA P2P parallel degree (K) of Hybrid P2P |

### Parameters under distributed.cp_plan

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `kda_backend` | `str` | `"kcp"` | KDA backend of Kimi K3; valid values are `kcp` and `hybrid_p2p` |
| `mla_backend` | `str` or `None` | `None` (normalized to `"ulysses"` after validation) | MLA backend of Hybrid P2P; valid values are `ulysses` and `kv_allgather`; `kv_allgather` is available only in Hybrid P2P |
| `ulysses_function_patches` | `list[mapping]` or `None` | `None` | Attention function replacement list: `target_functions` specifies the functions to be replaced (fully qualified names), and `type` specifies the replacement type (`full_attention`, `gated_delta_net`, etc.; Callable custom attention is also supported). Setting it to `[]` explicitly indicates that the model manages the Ulysses forward itself (such as GLM-5.3-Flash, which needs no replacement); models with a built-in Ulysses forward should also set it to `[]` explicitly. Other models must configure the corresponding replacements when `ulysses_parallel_size > 1`; validation raises an error if this key is not set |
| `kcp_function_patches` | `list[mapping]` or `None` | `None` | Replacement list for KCP scenarios; `type` additionally supports `kda` (state-parallel KDA forward). Setting it to `[]` explicitly indicates that the model manages the KCP forward itself; validation raises an error when this key is not set and `kcp_parallel_size > 1` |
| `kv_allgather_function_patches` | `list[mapping]` | `[]` | Function replacements for the KV-AllGather scenario |
| `kv_allgather_native` | `bool` | `false` | Declares that the model natively implements KV-AllGather (such as GLM-5.2), so `kv_allgather_function_patches` does not need to be configured |
| `loss_function_patches` | `list[mapping]` | `[]` | Loss function replacements (such as `causal_lm_loss`), ensuring correct loss synchronization after CP sharding |
| `qsa_cp_query_chunk_size` | `int` or `None` | `None` | Query chunk size of Qwen3.8 QSA under CP; `None` uses the model default of 128 |
| `qsa_sparse_gather` | `bool` or `None` | `None` | Whether Qwen3.8 collects only the KV selected by QSA; setting it to `true` is recommended for long sequences |
| `tnd_exchange_style` | `str` | `"full_prefix"` | Takes effect only for packed-TND; valid values are `full_prefix` and `halo_prefix`: `full_prefix` exchanges the complete KV prefix of each document, while `halo_prefix` exchanges only the trailing rows still readable by the local window, resulting in less communication |

## Working with module_patches

Ulysses CP usually requires replacing the forward of the model backbone (to change the attention invocation and the sequence sharding approach):

```yaml
module_patches:
  - target: transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Model.forward
    replacement: fsdp_turbo.models.qwen.qwen3_5_moe.qwen3_5.qwen3_5_model_forward
```

FSDPTurbo provides replacement implementations for several mainstream models (see `fsdp_turbo/models/`).

## Relationship between KCP and Ulysses

They describe the same CP domain: the sequence is still sharded along a single axis, with each type of layer choosing its own decomposition; they are mutually exclusive, and validation raises an error when both are greater than 1.

- **MLA/DSA with KCP**: KV-AllGather + matrix absorption. The sequence keeps contiguous sharding; each layer all-gathers only the compressed KV latents (`kv_lora_rank`), folds `W_UK`/`W_UV` into the query, and then performs sparse attention only on the causal prefix of its own rank; query and output involve no communication. It requires `dsa_implementation: "sfa"`; the dense path cannot be absorbed and falls back to Ulysses.
- **KDA with KCP**: each rank keeps all heads and its local shard; the short-convolution halo and the delta-rule recurrence state are passed across ranks by the kernel, without head/sequence exchange.
- **Ulysses only**: both types of layers use head/sequence all-to-all, and KDA holds the full sequence on each rank; the Ascend C fused backward supports at most 1024 chunks of 64 tokens (about 64k tokens), beyond which it falls back to the Triton backward.

For hybrid models (such as GLM-5.3-Flash), only `kcp_parallel_size` needs to be set; MLA and KDA each use their own decomposition on the same CP group, and no additional patches are required. When the forward is already built into the model class, set `ulysses_function_patches` and `kcp_function_patches` to `[]` explicitly.

Additional constraints of the KV-AllGather path: the local sequence length on each rank must be an integer multiple of `index_kpool` (default 16); before sharding, pad the fused sequence to `cp_size * index_kpool`, and the labels are aligned by `cp_compute_lm_loss`. `data.batch_size` must be 1; cache, left padding, and `chunk_batch` are not supported. With contiguous sharding, the larger the rank, the longer the causal prefix, and the indexer scoring volume is at most about twice the average in the worst case.

## KDA Configuration

The three KDA modes (Ulysses, KCP, and Hybrid P2P) are selected by combining `kda_backend` with the parallel degrees:

| Mode | `kda_backend` | `ulysses_parallel_size` (U) | `kcp_parallel_size` | `kda_p2p_parallel_size` (K) |
|---|---|---|---|---|
| Ulysses | `kcp` | >1 | 1 | 1 |
| KCP | `kcp` | 1 | >1 | 1 |
| Hybrid P2P | `hybrid_p2p` | ≥1 | 1 | ≥1 |

Under KCP, the sequence is sharded sequentially. The KDA layers first merge the state digests locally and then obtain the initial state of each shard through AllGather and prefix computation, without collecting the full Q/K/V; the MLA layers reuse the Ulysses all-to-all, only switching the communication group to the KCP group. For MLA/DSA models that support matrix absorption (such as GLM-5.3-Flash), MLA/DSA switches to KV-AllGather with matrix absorption; see [Relationship between KCP and Ulysses](#relationship-between-kcp-and-ulysses).

Hybrid P2P shards heads in the U group and merges states via P2P in the K group, with a full CP size of `P=U*K`, where K=`kda_p2p_parallel_size`.
U=1 degrades to P2P, K=1 degrades to Ulysses, and U=K=1 involves no cross-process CP communication.

Hybrid P2P configuration example (the `cp_plan` is fully set; keep the other configurations as needed):

```yaml
model:
  attn_implementation: eager
distributed:
  ulysses_parallel_size: 2
  kcp_parallel_size: 1
  kda_p2p_parallel_size: 4
  cp_plan:
    kda_backend: hybrid_p2p
    mla_backend: ulysses
    ulysses_function_patches: []
    kcp_function_patches: []
    kv_allgather_function_patches: []
    loss_function_patches: []
module_patches: []
```

The KDA-specific P2P state communication lives in `distributed/context_parallel/kda_hybrid/p2p.py`; the top-level `hybrid_cp.py` provides the common runtime and bindings, and `kcp/` retains the one-dimensional KCP implementation.

Hybrid P2P requires no function replacement; set the patch lists to `[]`. `mla_backend: ulysses` uses sequential sharding,
while `kv_allgather` uses head-tail sharding; MLA always communicates over the full P domain, and the latter does not require enabling a separate KV-AllGather parallel axis. Ring is not supported yet.

Hybrid P2P usage restrictions:

- `kcp_parallel_size` remains 1 for Hybrid P2P; `kda_p2p_parallel_size` remains 1 for Ulysses/KCP.
- U and K must be powers of 2 (including 1), the number of processes must be divisible by P, and the remaining FSDP/EP parallel degree constraints must be satisfied.
- The number of KDA heads must be divisible by U; when MLA uses Ulysses, its number of query heads must be divisible by P.
- `data.batch_size=1`, `tensor_parallel_size=1`, and `kv_allgather_parallel_size=1`; chunk batch, chunk loss, packed input, and cache are not supported; only padding of a single contiguous valid-token interval is supported.
- The NPU requires a matching `fla_npu` staged interface, with Q/K/V in BF16, head_dim=128, and chunk_size=64; the model's `gate_lower_bound` must be in `[-5,0)`, and the gate of a trained model must not be modified to bypass the restriction.

## CP Loss Synchronization Mechanism

CP shards the sequence across multiple ranks, with each rank holding only a partial sequence segment. To ensure correct loss computation:

1. **Global label shift**: before loss computation, the label shift `shifted_labels[..., :-1] = labels[..., 1:]` must be performed on the full sequence, and the shifted labels are then sharded to each CP rank, preserving the training samples across rank boundaries.
2. **Loss function replacement**: through `loss_function_patches`, the native loss function (such as `ForCausalLMLoss`) is replaced with a CP-aware version, avoiding repeated in-sequence shifts. Models with a built-in CP loss do not need to configure replacements.
3. **Cross-rank synchronization**: the loss within the CP group is already synchronized in the forward pass, so no additional all-reduce is required.

CP loss is compatible with older models that do not pass extra arguments, and with the calling convention since Transformers 5.17 in which Qwen3.5 passes `**kwargs` to the loss. At module load time, the function signature of `torch.nn.functional.cross_entropy` is read, and only the arguments it explicitly supports as keyword arguments are forwarded, excluding `input`, `target`, `ignore_index`, and `reduction`, which are already passed by CP. Model forward arguments such as `use_cache` are not passed to the cross entropy; the original behavior of `weight`, `label_smoothing`, and the legacy `size_average` and `reduce` arguments is preserved, and the `reduction` argument is still specified by CP.

If `shift_labels` is provided, it must be the labels already shifted on the full sequence; the loss pads and shards them directly without shifting again. If not provided, the global shift flow on the full `labels` is used. `num_items_in_batch` accepts a Tensor or an integer and represents the global normalization count; if not provided, the valid-token count within the CP group is used.

## Engram Boundary Tokens under KV-AllGather

DeepSeek-V4.1's KV-AllGather CP cuts the sequence into contiguous equal-length shards, keeping Q local and KV globally visible. When Engram is enabled, n-gram hashing needs to look back at most `max_ngram_size - 1` tokens to the left of the current position. To prevent n-grams at shard boundaries from being truncated, each CP rank no longer all-gathers the full sequence but instead uses a single variable-length all-to-all:

1. Rank r sends the last `max_ngram_size - 1` tokens of its shard to rank r+1.
2. Rank 0 has no left neighbor, so its halo is filled with the Engram pad token — exactly the same replacement value used by `NgramHashState` when an n-gram look-back crosses the start of the sequence.
3. Each rank computes the hashes on `[halo | local shard]` and then cuts back to the local rows.

## Ulysses × KV-AllGather Combination

Models that natively implement KV-AllGather can be combined with Ulysses. The three modes share one set of configuration:

| Mode | Configuration | Description |
|---|---|---|
| Ulysses only | `kv_allgather_parallel_size: 1`, `ulysses_parallel_size: U` | Existing path; each rank holds a contiguous sequence shard, and Q performs head/seq all-to-all |
| KV-AllGather only | `kv_allgather_parallel_size: K`, `ulysses_parallel_size: 1` | Flat KV-AllGather; each rank holds two macro chunks and only gathers KV |
| Combined | `kv_allgather_parallel_size: K`, `ulysses_parallel_size: U` | Ulysses all-to-all first, then gather KV across the K axis |

Combined mode example (8 machines, 64 NPUs, 512k, CP=32):

```yaml
distributed:
  fully_shard_parallel_size: 64
  kv_allgather_parallel_size: 16
  ulysses_parallel_size: 2
  expert_parallel_size: 32
  cp_plan:
    kv_allgather_native: true
    ulysses_function_patches: []
    kv_allgather_function_patches: []
```

### Balanced Nested Sharding

Let `S` be the global sequence length, `K=kv_allgather_parallel_size`, and `U=ulysses_parallel_size`:

```text
s = S / (2K)      # macro chunk length
m = s / U         # micro chunk length (two per rank)
Constraint: S % (2*K*U) == 0
```

Rank `(k,u)` locally holds macro `k` and the `u`-th micro chunk of `2K-1-k`:

```text
[ k*s + u*m : k*s + (u+1)*m ]
[ (2K-1-k)*s + u*m : (2K-1-k)*s + (u+1)*m ]
```

Ulysses stage: Q performs head/seq all-to-all within the U group, and KV is all-gathered along the U group, yielding two contiguous macro blocks. KV-AllGather stage: each Ulysses group all-gathers along the K axis and reorders back to the global order as `[0,2,...,2K-2,2K-1,...,1]`. Each macro block then performs sparse attention and DSA top-k with its own causal prefix:

```text
Query range of macro c: [c*s, (c+1)*s)
KV prefix:            [0, (c+1)*s)
query_offset = c*s
```

In this way, the attention workload of each rank is independent of `k` (equal across ranks), avoiding the worst-case load imbalance of `2K-1` times under contiguous sharding.

### Constraints and Notes

- Only causal, fixed-length, padding-free sequences are supported; `S % (2*K*U) == 0`.
- `data.batch_size` must be 1; `tensor_parallel_size` must be 1.
- Cannot be enabled together with KCP.
- `num_attention_heads % U == 0`.
- `use_sparse_flash_attn: true` is required; the KV-AllGather path uses MLA-absorbed prefix-KV sparse attention.
- Native implementations do not require `kv_allgather_function_patches`: GLM-5.2 models declare this through `cp_plan.kv_allgather_native: true`; other models only need to implement `set_context_parallel_group(group)` (the CP group is injected when this method is implemented).

See [GLM-5.2 example](../../../examples/glm5_2/README.md) for the combined-mode example and reference configuration of GLM-5.2.

## Notes

- **Sequence length alignment**: `max_seq_length` should be divisible by the CP degree (the one of `ulysses_parallel_size` and `kcp_parallel_size` that is greater than 1), to avoid unequal-length segments during sequence sharding.
- **DeepSeek-V4 compressor CP single-axis limitation**: when `compressor_full_attention` or `compressor_full_attention_transposed` is used, only one of `kv_allgather_parallel_size` and `ulysses_parallel_size` may be greater than 1, and the other must be 1; enabling both axes simultaneously raises an error at the configuration stage. The mask/compressor/attention semantics of DeepSeek-V4 attention live in `fsdp_turbo/models/deepseek/deepseek_v4/context_parallel.py`; the CP communication side is integrated through the generic capability installer in `fsdp_turbo/distributed/context_parallel/patch.py`, and the generic CP attention wrapper does not directly carry the model implementation. If the plan is enabled but the model has no Transformers `DeepseekV4Attention`, initialization raises an explicit error. KCP does not yet support this DeepSeek-V4 compressor attention adaptation, and the configuration stage rejects the combination.
- **Data loading**: CP does not change the data loading approach; each DP rank still loads full samples, and the sequence sharding is done inside the model forward.
- **Chunk Loss of Qwen3.8 and Kimi K3 supports CP**: under CP, `memory.chunk_loss: true` can be set at the same time; in this case, the loss of Kimi K3 goes through the `cp_chunk_lm_loss` chunked path and does not materialize the full `[local_seq, vocab]` logits (about 200 GB/rank for a 1M sequence, CP=8, and vocab≈160k, dropping to about 2 GB after chunking). Models whose forward has a built-in CP chunk loss path (such as GLM-5.3-Flash) need no extra switch; this capability is determined by the model code. See [Chunk Loss Computation](./chunk_loss.md) for details.
- **Mutually exclusive with micro-batch chunking**: after enabling CP, `memory.chunk_batch` cannot be configured at the same time; the combination is explicitly rejected with an error at startup. See [Batch Chunking](./chunk_batch.md) for details.
- **Typical long-sequence configuration**: for 32k+ long-sequence training, `ulysses_parallel_size=2~4` is recommended, combined with recomputation and FSDP2.
- **KCP**: enabled with `kcp_parallel_size>1` (mutually exclusive with Ulysses); KDA passes the recurrence state across ranks, MLA/DSA use KV-AllGather on models that support absorption (requiring `dsa_implementation: "sfa"`), and fall back to Ulysses when absorption is impossible (such as dense). See the Kimi K3 configuration reference for details.

## Model Configuration Reference

- Configuration and training examples for the three KDA modes of Kimi K3 (Ulysses/KCP/Hybrid P2P): [Kimi K3 example](../../../examples/kimi_k3/README.md)
- CP configuration description for Qwen3.8: [Qwen3.8 example](../../../examples/qwen3_8/README.md)
- BSND long-sequence training and packed-TND context parallelism configuration for DeepSeek-V4.1: [DeepSeek-V4.1 example](../../../examples/deepseek_v41/README.md)
