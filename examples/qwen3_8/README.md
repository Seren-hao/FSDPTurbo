# Qwen3.8-Flash-Next训练示例

本目录提供Qwen3.8-Flash-Next多模态训练示例。[`config.yaml`](./config.yaml)默认启用2路Ulysses上下文并行（Context Parallel，CP），并支持KV-AllGather及两种方式组合。QSA全注意力和GatedDeltaNet（GDN）线性注意力均支持多batch。

## 环境依赖

运行前安装线性注意力依赖：

```bash
pip install fla-core==0.5.2 flash-linear-attention==0.5.2
```

请根据训练设备安装项目所需的PyTorch及对应设备环境，并准备模型权重、tokenizer和训练数据。在[`config.yaml`](./config.yaml)中设置`model.model_name_or_path`、`model.tokenizer_name_or_path`和`data.dataset_path`。

## 开启Ulysses CP

示例配置已包含QSA、GDN和loss的函数替换：

```yaml
distributed:
  tensor_parallel_size: 1
  kv_allgather_parallel_size: 1
  ulysses_parallel_size: 2
  cp_plan:
    ulysses_function_patches:
      - target_functions:
          - transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpTextAttention.forward
        type: qsa
      - target_functions:
          - transformers.models.qwen4_exp.modeling_qwen4_exp.Qwen4ExpTextGatedDeltaNet.forward
        type: gated_delta_net
    loss_function_patches:
      - target_functions:
          - transformers.loss.loss_utils.ForCausalLMLoss
        type: causal_lm_loss
    qsa_cp_query_chunk_size: null
    qsa_sparse_gather: false
```

- `ulysses_parallel_size`指定Ulysses并行度，默认值为2。
- `qsa`和`gated_delta_net`分别为QSA全注意力和GDN线性注意力启用CP前向计算；保留这两项以支持示例中的混合注意力层。
- `causal_lm_loss`使用CP感知的loss计算，处理全局标签移位和跨rank归一化。
- `qsa_cp_query_chunk_size`控制QSA的query分块大小，须为正整数；`null`沿用模型配置，未提供时使用128。
- `qsa_sparse_gather`控制是否只收集QSA选中的KV。示例默认为`false`；设为`true`可启用稀疏收集，两种路径均支持多batch。

模型的CP实现在`fsdp_turbo/models/qwen/modeling_qwen4_exp.py`：先完成图文融合，再按CP组切分序列。`train.py`将`cp_plan`中的QSA参数传入模型文本配置。

## 开启KV-AllGather CP

QSA和GDN的CP前向已内置KV-AllGather，无需另设`kv_allgather_function_patches`。在保留上述`ulysses_function_patches`和`loss_function_patches`的前提下，按需修改并行度：

| 模式 | `ulysses_parallel_size` | `kv_allgather_parallel_size` |
|---|---|---|
| 仅Ulysses | 大于1 | 1 |
| 仅KV-AllGather | 1 | 大于1 |
| 组合 | 大于1 | 大于1 |

例如，以下配置使用2路KV-AllGather，关闭Ulysses；其余`cp_plan`沿用示例配置：

```yaml
distributed:
  ulysses_parallel_size: 1
  kv_allgather_parallel_size: 2
```

组合模式下CP组大小为两种并行度的乘积。修改并行度时，还需根据实际进程数调整FSDP、EP、VP等配置。

## 启动训练

配置模型路径、数据路径及并行度后，从仓库根目录运行：

```bash
bash examples/qwen3_8/run.sh
```

`run.sh`默认使用4个节点、每节点16个进程；`NNODES`、`GPUS_PER_NODE`、`MASTER_ADDR`和`MASTER_PORT`可按训练环境设置。也可通过`CONFIG_FILE`选择配置文件，或通过`NUM_HIDDEN_LAYERS`和`ULYSSES_SIZE`覆盖层数及Ulysses并行度。实际启动进程数必须满足配置中的各并行组要求。

更多通用配置说明见[上下文并行](../../docs/zh/features/context_parallel.md)。
