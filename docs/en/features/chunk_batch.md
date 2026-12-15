# Batch Chunking

Batch chunking (Chunk Batch) splits the forward of the specified modules along the batch dimension into smaller micro-batches executed segment by segment, then concatenates the outputs back to the original shape, reducing the memory peak of a single module's forward/backward pass.

## Background and Challenges

In large-batch-size / long-sequence training scenarios, the memory usage of some modules is proportional to the batch size:

- The activations of decoder layers grow linearly with the batch size, and the activation peak of a single layer's forward may far exceed the level amortized over each sample.
- Modules such as large-vocabulary projections and MoE grouped computation produce temporary workspace proportional to the batch size during the forward pass.
- When the batch dimension cannot be further reduced (for example, due to throughput requirements or data-parallelism limits), even if the overall batch size is appropriate, the computation peak of a single module may still hit the memory ceiling, causing an OOM.

Recomputation (trading time for activation memory) and activation offload (trading transfers for activation memory) cannot compress the peak of temporary workspace produced instantaneously during a module's forward pass, so a means of chunking along the batch dimension is required.

## Solution

Batch chunking splits the forward of the modules specified by the configuration along the batch dimension into several micro-batches, executes them segment by segment, and then concatenates the outputs back to the original shape:

- Fully transparent to the caller (prerequisites below): the input and output shapes of the module are the same as when it is not enabled, without invading the training code.
- The memory peak drops from `O(full_batch)` to `O(chunk_mbs)`: activations and temporary workspace proportional to the batch size are materialized only at the scale of a single micro-batch.
- The execution semantics are the same as those of the whole batch (same prerequisite): each micro-batch independently goes through the module forward once, and the backward pass accumulates gradients normally at micro-batch granularity.

The common prerequisite for the above transparency and semantic consistency is that `chunk_arg_indexes` and `chunk_kwarg_names` must cover **all tensor inputs carrying the batch dimension** among the forward arguments of the module. A batch-dimension tensor not listed in the chunking configuration is passed through as the full batch, while the remaining inputs have already been chunked to the size of `chunk_mbs`; within the same forward pass, tensors whose first dimension is `full_batch` and `chunk_mbs` will be received at the same time—typically, when `hidden_states` is chunked but `attention_mask` is not, the forward phase directly hits a shape mismatch, or silently computes a wrong result under broadcasting semantics.

## Core Mechanism

Batch chunking is implemented by `chunk_batch_modules` in `fsdp_turbo/memory/chunk_batch/chunk_batch.py`: it matches modules according to the `apply_modules` pattern and wraps their forward, and is applied automatically in the `FSDPTurbo` initialization process. The wrapped forward executes as follows:

1. **Infer the full batch size**: read along `batch_dim` from the first configured positional argument (`chunk_arg_indexes[0]`) or keyword argument (`chunk_kwarg_names[0]`); if no tensor input can be inferred, a `ValueError` is raised.
2. **Skip on demand**: when the full batch size ≤ `chunk_mbs`, chunking only adds overhead, so the original forward is passed through directly.
3. **Execute micro-batch by micro-batch**: the number of chunks is `ceil(full_batch / chunk_mbs)` (note that `chunk_mbs` is the batch size of each micro-batch, not the number of chunks). Each micro-batch only chunks the configured positional argument indexes and keyword argument names; chunking acts recursively on tensors and nested tuple/list/mapping structures, and non-tensor values (flags, cache objects, `None`, etc.) are passed through unchanged. For example, when the input shape is `[4, 2048, hidden]` and `chunk_mbs=1`, the forward is executed 4 times with inputs of `[1, 2048, hidden]`.
4. **Concatenate the outputs**: the outputs of the micro-batches are concatenated back along `batch_dim` to `[4, 2048, hidden]`, supporting return values in tensor form and tuple/list form (whose first element is `hidden_states`).

In the feature wrapping order of `FSDPTurbo` initialization (`recompute` → `swap_activation` → `chunk_batch`), batch chunking is the **outermost layer**: the input is first chunked into micro-batches, and each micro-batch then independently passes through the activation swapping and recomputation-wrapped module forward, so the final call chain is:

```text
forward() → chunk batch splits micro-batches (outermost layer)
              → activation swapping (swap activation) wrapper
                    → recomputation wrapper
                        → original single-chunk forward (innermost layer)
```

Therefore, batch chunking can be stacked with memory optimization features such as recomputation and activation swapping: the former compresses the peak proportional to the batch dimension, while the latter compresses the peak proportional to the activation scale, so their dimensions of effect are complementary.

## Configuration

Enable it in the `memory` section of `config.yaml`:

```yaml
memory:
  chunk_batch: true
  chunk_batch_plan:
    chunk_mbs: 1
    apply_modules:
      - model.layers.{*}
    batch_dim: 0
    chunk_arg_indexes: [0]
    chunk_kwarg_names: ["hidden_states", "attention_mask"]
```

| Parameter | Description |
|---|---|
| `chunk_batch` | Master switch for batch chunking |
| `chunk_batch_plan.chunk_mbs` | Micro-batch size after chunking; default `1` |
| `chunk_batch_plan.apply_modules` | List of modules to which chunking is applied, supporting the `model.layers.{*}` wildcard |
| `chunk_batch_plan.batch_dim` | The tensor dimension representing the batch; usually `0` for Hugging Face decoder layers |
| `chunk_batch_plan.chunk_arg_indexes` | List of positional argument indexes to be chunked along the batch dimension |
| `chunk_batch_plan.chunk_kwarg_names` | List of keyword argument names to be chunked along the batch dimension |

> [!NOTE]
>
> When `chunk_batch` is enabled, `chunk_arg_indexes` or `chunk_kwarg_names` must be specified; otherwise a configuration validation error is raised at startup. The two must also cover all tensor inputs of the module that carry the batch dimension; otherwise the forward phase raises an error due to a shape mismatch or produces a wrong result under broadcasting semantics (see the "Solution" section).

## Relationship with Context Parallelism (CP)

Batch chunking and CP are **incompatible and cannot be enabled at the same time**; the current implementation does not support using the two together.

Although both relieve memory pressure in large-batch / long-sequence scenarios, their chunking paths conflict with each other:

- After CP is enabled, the model backbone forward is replaced with a CP-aware implementation. Before entering the decoder layers, the input has already been sharded along the **sequence dimension** to each CP rank, the attention computation is also replaced with a CP-aware version that exchanges sequence/head-dimension information through cross-rank communication (such as the all-to-all of Ulysses), and the global causal mask is reconstructed based on the local input of this rank.
- Batch chunking, on the other hand, wraps the forward of the decoder layers (see `fsdp_turbo/memory/chunk_batch/chunk_batch.py`), slices the input along the **batch dimension** and executes it block by block, and then concatenates the outputs back to the original shape.
- Both mechanisms take effect by taking over the forward entry. When stacked, the shape conventions relied upon by sequence sharding, mask reconstruction, cross-rank communication, and output concatenation are no longer guaranteed, and the current implementation provides no combined adaptation.

> [!NOTICE]
>
> Enabling batch chunking and CP at the same time is directly rejected with an error during the configuration validation phase (`validate_cp_config` of `FSDPTurboConfig`) and never enters training; do not use them in combination.

## Applicable Scenarios

- Excessive single-layer forward memory peak during large-batch-size training
- Module temporary workspace scaling with the batch size (such as large-vocabulary projections, MoE grouped computation)
- Combined use with techniques such as recomputation and activation swapping
