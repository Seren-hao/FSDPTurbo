# Sample Length Balancing

When the micro-batches of each data rank contain the same number of samples, their effective token counts can still differ greatly. With sample length balancing enabled, the DataLoader estimates the load by token count and redistributes samples within the same global micro-batch.

## Configuration

```yaml
data:
  batch_size: 4
  balance_sample_lengths: true
  # sample_length_column: token_count
```

| Configuration Item | Default Value | Description |
|---|---|---|
| `data.balance_sample_lengths` | `false` | Balances the load across multiple data ranks. Requires `data.batch_size` to be an integer greater than 1, and the samples must not be packed. |
| `data.sample_length_column` | `null` | Optional precomputed token count column; the values must be non-negative integers. For image-text samples, the total length after visual token expansion can be filled in. |

When the length column is omitted, pure-text samples preferably count the effective tokens via `attention_mask`. Image-text samples preferably use the processor's `measure_document()`; other processors estimate the length from the rendered text. The latter estimate only counts the text and its media placeholders. On datasets where the image size or quantity varies greatly, the precomputed length can override this estimate. For local image-text JSONL with a specified length column, the DataLoader reads the lengths together when building the offset index and queries them directly from memory during sampling. Other lengths are read on demand, and each process caches the lengths already read.

## Distribution Behavior

- The sampler follows `DistributedSampler`'s global shuffle and tail-padding rules. The global sample set of each step, the number of samples per rank, and the number of steps are consistent with default sampling.
- Within each global micro-batch, long samples are allocated first, placing each sample on a rank that still has capacity and the fewest accumulated tokens. If this scheme does not reduce the maximum rank load or improve the distribution under the same maximum load, the default allocation is kept.
- TP and CP replicas reuse the result of the same data rank. Distribution depends only on the global sample order and lengths, requiring no additional inter-process communication.
- Checkpoint-based resumable training restores the epoch and position according to this data rank's sampling count. For the same data source, the checkpoint validates the digest of the ordered sample content, the balancing switch, the batch size of each rank, the sampler's shuffle and seed, the length configuration, and the number of data ranks. When resuming with balancing enabled, a checkpoint with matching recorded digest and sampling settings is required.
- Local image-text JSONL computes the digest when building the offset index. Other local single files compute the digest over the raw file content, and the remaining datasets compute the digest over the loaded line order. When resuming, the tokenizer, the processor, and the external media content referenced by the records must be kept consistent.

The balancing target is the effective token count of each rank. When fixed-length padding is used, the computational cost of execution still depends on the padding and the kernel implementation. Models that normalize loss by the rank-local token count may also obtain different loss values due to batch regrouping.
