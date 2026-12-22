# 词表并行

FSDPTurbo面向超大词表嵌入表（如Qwen4-Exp的PLE n-gram表，~510亿参数）提供词表并行（Vocabulary Parallel，VP），将`nn.Embedding`的`[vocab, dim]`权重沿词表维（dim 0）切分到多个设备，token ID通过All-to-All通信分发到持有对应词表分片的设备上查表，使超大嵌入表**常驻设备且可训练**。VP是专家并行（EP）在嵌入表上的对应物：专家按专家维切分，嵌入表按词表维切分。

## 配置方法

在`distributed`段配置词表并行度与VP计划（以Qwen4-Exp PLE n-gram表为例）：

```yaml
distributed:
  vocab_parallel_size: 8
  vocab_fully_shard_parallel_size: 1
  vocab_data_parallel_size: 1
  vp_plan:
    apply_modules:
      - model.language_model.layers.{*}.ple.ple_embedding.ngram_embedding
```

完整训练示例见`examples/qwen3_8`。

## 参数说明

| 参数 | 说明 |
|---|---|
| `vocab_parallel_size` | 词表并行度，嵌入表按词表维切分到VP组 |
| `vocab_fully_shard_parallel_size` | 词表FSDP2（V-FSDP）并行度，对VP分片进一步全分片；不设置时自动按`world_size // (vocab_parallel_size × vocab_data_parallel_size)`计算 |
| `vocab_data_parallel_size` | 词表数据并行度，int类型，可选，默认`1`，无单位；取值范围为正整数；与`vocab_parallel_size`、`vocab_fully_shard_parallel_size`共同构成进程网格，三者乘积须等于进程总数，省略V-FSDP时`vocab_data_parallel_size × vocab_parallel_size`须为正且能整除进程总数 |
| `vp_plan.apply_modules` | 应用VP的模块列表，支持`model.language_model.layers.{*}`通配符，匹配目标必须是`nn.Embedding` |
| `vp_plan.apply_vfsdp_modules` | 应用V-FSDP的模块列表，默认与`apply_modules`相同 |
| `vp_plan.gradient_divide_factor` | 回传All-to-All的梯度除法因子，默认`WORLD_SIZE`（与FSDP对稠密参数的梯度平均语义一致） |
| `vp_plan.freeze` | 默认`false`。设为`true`时，从原始检查点按行载入冻结的Host VP词表，训练断点省略这些权重 |

## 功能原理

1. **权重切分**：`vocab_parallelize_modules`将匹配到的嵌入权重沿词表维`Shard(0)`切分为DTensor，并记录各rank的词表区间`[start, end)`。对驻留主机的表（如经`/dev/shm`共享的PLE表），仅将本rank的分片搬上加速器，避免整表上卡导致OOM。
2. **All-to-All查表**：模块forward替换为all-to-all dispatcher：按token ID所属rank排序分组 → All-to-All分发ID → 各rank用本地分片`F.embedding`查表 → 可微分的All-to-All回传嵌入向量 → 逆排列恢复输入顺序。VP组同时充当数据并行组（各rank嵌入不同的token）。
3. **V-FSDP二级分片**：`vocab_fully_shard_modules`在VP分片之上叠加FSDP2全分片，单卡显存进一步降为`[vocab/(vp×vfsdp), dim]`，forward解分片只重组本rank的连续词表窗口，任何rank都不会物化整表。
4. **纯VP模式**：当`vocab_data_parallel_size × vocab_fully_shard_parallel_size == 1`时跳过fully_shard，VP参数保持在FSDP单元之外，混合精度转换与梯度除法改在回传All-to-All中完成。

VP使用独立的`vdp/vfsdp/vp` mesh，可与专家并行共存。`FSDPTurbo`在应用FSDP之前执行VP：V-FSDP模块由`vp_plan`接管（相关模块自动从`fsdp_plan.apply_modules`移除），纯VP模块自动加入`fsdp_plan.ignored_modules`，均无需手动调整FSDP计划。

## 模块要求

- 匹配目标必须是`nn.Embedding`。
- 不支持`nn.Embedding`的`max_norm`、`scale_grad_by_freq`与`sparse`选项。

## 注意事项

- **开启条件**：默认模式下，`vocab_parallel_size > 1`且`vp_plan.apply_modules`非空时启用VP。设置`vp_plan.freeze: true`后允许`vocab_parallel_size: 1`，仍须指定目标模块并启用`host_by_cpu`，否则配置校验抛出`ValueError`。
- **并行度组合约束**：网格中VDP、V-FSDP与VP的乘积等于进程总数。省略V-FSDP时，VDP与VP的乘积必须为正且能整除进程总数。例如12个进程配置VP为4、VDP为2时无法划分，配置VDP为3时可推导出V-FSDP为1。显式设置V-FSDP时，网格按V-FSDP和VP的乘积推导VDP。
- **与FSDP的关系**：VP模块不能被祖先FSDP单元接管，配置校验会自动处理模块归属，无需手动调整。
- **分片策略**：V-FSDP沿用`fsdp_plan.fsdp_implementation`选择的实现。在PyTorch 2.15下，已验证的分片路径为默认的原生FSDP（`native`）。
- **显存估算**：以~51B参数（bf16）的PLE表为例，`vp=8, vfsdp=1`时每卡约12.8GB参数量及对应优化器状态。

VP按DTensor的`Shard(0)`切分词表，末尾分片可能较短或为空。权重与断点均使用原始词表行数，输入ID范围为`[0, num_embeddings)`。

设置`distributed.vp_plan.host_by_cpu: true`可将不使用`padding_idx`的词表保留在主机。V-FSDP大小为1，VP切行，VDP复制相同的窗口，VP与VDP大小的乘积等于进程总数。VP大于1时通过all-to-all查表。

如需保留训练断点中的冻结权重，请在应用VP之前让所有rank对同一张表调用`embedding.weight.requires_grad_(False)`。冻结表仍可查表和预取，不收集行梯度，不参与梯度裁剪或优化器更新。后续可训练层仍能正常反向传播。

可训练词表的副本在裁剪或更新前按行汇总梯度。优化器工厂为可训练的主机词表选择SparseAdam，统一裁剪入口将稀疏梯度计入全局范数。未命中行的权重及状态保持原值，该更新不对词表应用AdamW权重衰减。

CPU词表默认启用请求端去重（`dedup`）、设备端跨microbatch合并梯度（`device_merge`）和侧流异步回传梯度（`async_offload`），可分别关闭。`device_merge: true`时保留各microbatch的设备梯度，在裁剪或更新前统一排序合并，再回传唯一行；关闭时可设置`device_sort: true`，对每次回传的行排序，跨microbatch合并仍在CPU执行。`device_sort`默认关闭，与MM一致。启用`prefetch: true`后，各rank可提前调用`finish = embedding.vp_prefetch(ids)`，消费时调用一次`finish()`。此时开启`prefetch_split`会将第二次all-to-all推迟到消费时执行。主机词表关闭预取时，`prefetch_split`不起作用。设备词表要求`prefetch`和`prefetch_split`均关闭。各rank必须以相同顺序发起并完成集合通信。

训练续跑使用DCP。

SparseAdam复用PyTorch稀疏更新公式，动量通过`zeros_like(param)`创建，dtype与词表参数一致，与MM保持一致。

### 冻结主机词表

在外部训练框架中，若原始词表在训练期间保持不变，可让FSDPTurbo直接读取本rank负责的行。配置中只选择未共享权重且未设置`padding_idx`的`nn.Embedding`，并启用`host_by_cpu`。V-FSDP大小必须为1。

设置`vocab_parallel_size: 1`时，每个rank在主机上加载一份完整的冻结词表，查表时跳过all-to-all。请按每台主机上的rank数和模型副本数预留锁页内存。

```yaml
distributed:
  vocab_parallel_size: 2
  vocab_fully_shard_parallel_size: 1
  vp_plan:
    apply_modules: ["model.embed_tokens"]
    host_by_cpu: true
    freeze: true
```

所有rank在初始化进程组后从`fsdp_turbo.distributed.vocab_parallel`导入并调用`load_frozen_vocab_model(model_cls, config, weights_path, dtype, plan)`，其中`config`为模型的Hugging Face配置，`plan`为已校验的`distributed.vp_plan`。使用返回的模型构建`FSDPTurbo`，再由调用方同步rank 0加载的普通权重。检查点目录需包含`model.safetensors.index.json`。每张BF16表可以保存为`<模块名>.weight`，或从0开始连续编号的`<模块名>.shard_N.weight`。分片行数允许不同。

冻结表不进入优化器、`state_dict`或常规权重同步。恢复训练时所有rank必须能读取同一份原始检查点。导出独立模型时，所有rank消费`turbo.export_hf_weights(weights, include_frozen_vocab=True)`，rank 0在普通权重之后按原始键名读取并写出冻结表。调用方负责同步写盘错误。

### 优化器职责

`create_optimizer(model, config=...)`通过`host_vocab_row_grads(model)`取得主机词表权重和行梯度累加器的配对。所有主机词表均从普通优化器中排除，只有可训练的主机词表交给`VocabSparseAdam`。若模型还有普通参数，`VocabOptimizer`组合普通优化器和稀疏优化器，为调度器、清梯度和DCP提供统一入口。只有可训练的主机词表时直接使用`VocabSparseAdam`。主机词表全部冻结时，其他参数继续使用配置的普通优化器。

Trainer向工厂提供钩子安装回调。工厂把量化缓存清理和状态预取钩子挂到`optimizer_type`路径创建的普通优化器上。若普通优化器为`AdamWSwap`，`optimizer.clip_grad_keep_on_device: true`也适用于组合优化器中的普通梯度。主机词表的有效行梯度由稀疏优化器处理。

`VocabOptimizer`负责主机VP的组合状态与DCP恢复。命名优化器使用`MultiOptimizer`及其参数路由清单。存在可训练的主机词表时，需使用`optimizer_type`配置优化器。

安装VP时，每个匹配的`embedding`都在模块上登记权重的放置方式。设备表与主机表均由VP管理，通用权重物化和HF广播仅对常驻主机的表采用CPU放置。

VP对`meta`主机词表只分配当前rank的CPU分片。训练入口需在首次查表前完成模型初始化或加载权重。从零随机初始化时，模型初始化流程需要保证不同VP分片使用不同的随机序列，并保证同一分片的VDP副本一致。
