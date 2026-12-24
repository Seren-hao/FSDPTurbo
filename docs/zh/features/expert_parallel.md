# 专家并行

FSDPTurbo面向MoE（Mixture-of-Experts）模型提供专家并行（Expert Parallelism，EP），将专家按专家维切分到多个设备，token通过All-to-All通信分发到持有对应专家的设备上计算。

## 配置方法

在`distributed`段配置专家并行度与专家计划：

```yaml
distributed:
  expert_parallel_size: 8
  expert_fully_shard_parallel_size: 1
  ep_plan:
    apply_modules:
      - model.language_model.layers.{*}.mlp.experts
    dispatcher: "all2all"
    apply_efsdp_modules:
      - model.language_model.layers.{*}.mlp.experts
```

## 参数说明

| 参数 | 类型 | 是否必填 | 默认值 | 取值范围/约束 | 说明 |
|---|---|---|---|---|---|
| `expert_parallel_size` | int | 可选 | `1` | 正整数；专家总数须能被其整除（EP初始化时断言）；与`expert_fully_shard_parallel_size`的乘积须整除进程总数 | 专家并行度，将experts模块按专家维切分到EP组；大于1时启用EP |
| `expert_fully_shard_parallel_size` | int | 可选 | `1` | 正整数；与`expert_parallel_size`的乘积须整除进程总数；`dispatcher: moonep`时为`1`须留空`ep_plan.apply_efsdp_modules`、大于`1`须非空 | 专家FSDP2（EFSDP）并行度，对专家参数进一步全分片 |
| `ep_plan.apply_modules` | 字符串列表 | 启用EP时必填 | `[]` | 模块名模式列表，支持`model.language_model.layers.{*}.mlp.experts`通配符；`dispatcher: mega_moe`强制非空 | 应用EP的模块列表 |
| `ep_plan.dispatcher` | 字符串或callable | 可选 | `all2all` | 取值见下表；不支持的名称在`FSDPTurboConfig`初始化时抛出`ValueError` | 专家计算dispatcher |
| `ep_plan.fixed_router` | bool | 可选 | `false` | `true` / `false`；仅在`expert_parallel_size > 1`时生效 | 是否使用固定路由 |
| `ep_plan.apply_efsdp_modules` | 字符串列表 | 可选 | `[]` | 要求`expert_parallel_size > 1`（EP=1时仅告警、不生效）；`dispatcher: moonep`时EFSDP为`1`须留空、EFSDP大于`1`须非空 | 应用EFSDP的模块列表；未显式配置时自动取`apply_modules`中以`.experts`结尾的项 |
| `ep_plan.gradient_divide_factor` | float | 可选 | `null` | 未配置时由校验期按`expert_parallel_size × expert_fully_shard_parallel_size × edp`计算 | 专家梯度除法因子（特殊并行组合下需手动指定） |
| `ep_plan.moonep_config` | `MoonEPConfig` | 可选 | `null` | `dispatcher: moonep`时未配置会自动补齐默认对象；字段见[MoonEP dispatcher](#moonep-dispatcher) | `dispatcher: moonep`时的通信、显存与静态形状调优 |
| `ep_plan.use_fused_ops` | bool | 可选 | `true` | `true` / `false` | 使能昇腾融合算子：GEMM、Permute、Unpermute、SwiGLU |
| `ep_plan.use_swiglu` | bool | 可选 | `true` | `true` / `false` | 激活函数是否使用SwiGLU |
| `ep_plan.moe_chunk_size` | int | 可选 | `0` | `0`表示不切分（整段token为一个chunk）；与`moe_num_chunks`二选一，两者同时大于0时`moe_num_chunks`优先并告警 | 使能chunkmoe时，token所需要chunk成的size |
| `ep_plan.moe_num_chunks` | int | 可选 | `0` | `0`表示不切分；与`moe_chunk_size`二选一，两者同时大于0时本项优先并告警 | 使能chunkmoe时，token所需要chunk成的份数 |
| `ep_plan.chunk_moe_recompute` | bool | 可选 | `false` | `true` / `false`；仅在使能chunkmoe时生效 | 是否使能experts部分的重计算 |
| `ep_plan.enable_ep_balance` | bool | 可选 | `false` | 仅支持`all2all`与`allgather` dispatcher，其他取值在配置构造时报错 | 是否使能EP负载均衡 |
| `ep_plan.max_dup_experts_num` | int | 可选 | `2` | 整数且`≥0`（负值在配置构造时报错）；仅`enable_ep_balance`开启时生效 | 使能EP负载均衡时，每个ep rank上的冗余专家数 |

## Dispatcher类型

| dispatcher | 说明 |
|---|---|
| `all2all` | 逐专家调度，通用性最好 |
| `mc2` | 昇腾MC2加速的通信计算融合实现 |
| `domino` | Domino调度实现 |
| `allgather` | allgather调度实现 |
| `chunkmoe` | chunkmoe调度实现 |
| `custom_ep_forward_eager` | 自定义EP forward（eager语义），模型需实现`ep_forward_eager`接口 |
| `custom_ep_forward_fused` | 自定义EP forward（fused语义），模型需实现`ep_forward_fused`接口 |
| `moonep` | 基于对称内存的EP后端（BF16），要求`expert_parallel_size > 1`，详见 [MoonEP dispatcher](#moonep-dispatcher) |
| `mega_moe` | 基于DeepEP的MegaMoE BF16融合专家训练后端（未融合MoonEP），配置及约束见[MegaMoE](#megamoe) |

## 自定义EP forward

模型专家计算语义非标准时，可使用自定义dispatcher，并在专家模块上实现：

```python
def ep_forward_eager(self, hidden_states, top_k_index, top_k_weights, *, ep_group, fixed_router):
    """Run the expert computation with eager semantics.

    Args:
        hidden_states: Expert inputs, passed through as the model provides them.
        top_k_index: Expert indices selected by the router.
        top_k_weights: Routing weights of the selected experts.
        ep_group: Expert parallel process group.
        fixed_router: Value of ep_plan.fixed_router.

    Returns:
        The experts module output; FSDPTurbo uses it as the forward result.
    """
    ...

def ep_forward_fused(self, hidden_states, top_k_index, top_k_weights, *, ep_group, fixed_router):
    """Same signature as ep_forward_eager, with fused-operator semantics."""
    ...
```

自定义方法在专家模块forward中被调用，替代内置experts forward：输入按模型原样传入，FSDPTurbo不做reshape、top_k归一化与固定路由改写，返回值直接作为该模块的forward输出。量化专家还会额外收到`dispatch_preprocess_fn`、`alltoall_dispatch_fn`、`alltoall_combine_fn`与`fixed_router_fn`四个关键字参数。

普通GLU/SwiGLU结构的MoE模型使用内置 `all2all` / `allgather` / `chunkmoe` / `mc2` / `domino` dispatcher。
通信调度方式与融合算子开关分开配置：`dispatcher` 默认是 `all2all`，`use_fused_ops` 默认是 `true`。
旧的 `dispatcher: eager` 对应 `dispatcher: all2all` 加 `use_fused_ops: false`；
旧的 `dispatcher: fused` 对应 `dispatcher: all2all` 加 `use_fused_ops: true`。
旧名称或其他不支持的值会在 `FSDPTurboConfig` 初始化时抛出 `ValueError`，
直接调用 EP forward 工厂时，不支持的名称也会立即抛出 `RuntimeError`。
`custom_<method>` 和 callable dispatcher 保持现有调用约定。

## MoonEP dispatcher

`dispatcher: moonep` 使用 MoonEP 对称内存后端执行专家计算与通信：每卡固定接收 `S*K` 行 dispatched 激活（形状全程静态，关键路径上无设备标量回读主机），冗余专家按步规划并预取到对称内存槽位，权重梯度以 FP32 暂存并经 stage → rendezvous → reduce 三段式归约送回归属卡。

**约束（`FSDPTurboConfig` 校验期强制）：**

- `expert_parallel_size > 1`，且专家总数能被 EP 并行度整除。
- `expert_fully_shard_parallel_size`为`1`时MoonEP自己持有专家权重，`ep_plan.apply_efsdp_modules`须留空；大于`1`时专家分片由EFSDP持有、MoonEP维护池化镜像，`ep_plan.apply_efsdp_modules`须非空。
- 专家权重为 BF16 稠密 `nn.Parameter`，两个矩阵维度均为 128 的倍数；与 MoE 量化（`quantize.moe.*` 转换器、`quant_gmm`）互斥。
- CUDA 后端要求 EP 组同机且支持 NVLink/NVSwitch 多播，依赖 `moonep==0.0.1`；昇腾后端依赖 `npu_patch` 包（同一个 `moonep` 发行包按昇腾后端构建时提供）。

**静态形状派生：** `tokens_per_rank = data.batch_size * data.max_seq_length / ulysses_parallel_size`，`top_k` 从模型配置（`num_experts_per_token` / `num_experts_per_tok`）自动读取，二者一般不手填。昇腾的对称堆初始化前必须锁定 S/K，派生失败会在 `MoonEPRuntime.finalize` 时报错；CUDA 在首次专家前向推导后锁定。

**`MoonEPConfig` 调优项：** 下表是速查卡。`fsdp_turbo/distributed/expert_parallel/moonep/README.md` 把同一批旋钮按影响面分组，并给出每个默认值背后的实测数据。

| 字段 | 默认值 | 说明 |
|---|---|---|
| `num_sms` | `32` | 集合通信 kernel 使用的 SM 数 |
| `token_padding` | `128` | token 对齐粒度 |
| `comm_stream_priority` | `-1` | 通信侧流优先级（仅 CUDA 生效） |
| `async_finish` | `false` | 通信在侧流异步收尾。CUDA 上直接生效；昇腾上默认被屏蔽，需 `npu_async_comm: true` 才打开 |
| `tokens_per_rank` / `top_k` | 派生 | 静态形状覆写，一般不手填 |
| `recompute_dispatch` | `false` | 反向重放一次 dispatch，换取第一 GEMM 少存 `K` 倍激活；整层重计算已覆盖专家模块时冗余（会有告警） |
| `validate_plan_invariants` | `false` | 每步执行设备侧规划校验（默认仅首步） |
| `shmem_ip_port` | 派生 | 多机 EP 组的 CANN SHMEM bootstrap 端点，默认取 `MASTER_ADDR:MASTER_PORT+1` |
| `shmem_stream_barrier` | `true` | 昇腾用 CANN SHMEM 流序全局屏障替代主机同步 + `dist.barrier` |
| `trace_enabled` | `false` | 逐卡打印 MoonEP 阶段标记，用来定位无报错的集合通信挂死 |
| `trace_sync_enabled` | `false` | 每个标记处同步设备；会串行化流水线，仅调试用 |
| `vmm_probe_enabled` | `false` | 昇腾 VMM 分配失败时在当前进程内按尺寸扫描，区分单映射上限与进程总上限 |
| `npu_async_comm` | `false` | 昇腾才读取。为 true 时后端报告支持异步通信，`async_finish` 才会在侧流上跑。该路径尚未在真机验证，失步表现为挂死；步进停住就改回 false |

Kimi路由诊断在`ep_plan.router_debug`，服务于所有EP dispatcher，默认不设置即关闭：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `apply_custom_router` | `false` | 用合成路由替换 Kimi 真实打分；打开时 `target_max_vio` 须为有限且 ≥ 0 |
| `target_max_vio` | `-1` | 合成路由的目标最大违规度 |
| `router_mode` | `lognormal` | `exact` 或 `lognormal` |
| `record_load_balance` | `false` | 打印每层 expert 计数和 EP 组上的 global maxvio |

**EDP 复制维梯度同步：** `edp > 1` 时，`MoonEPRuntime.sync_replica_gradients` 在 EP 组归约之后、除数之前，对 FP32 home 梯度沿 1-D `edp` 组做 SUM，与 fused HSDP 在复制维上的 all-reduce 对应；`gradient_divide_factor` 仍按 `ep × efsdp × edp` 计算，保持不变。`edp = 1` 时不增加任何集合通信。

**验证入口：** 单测见 `tests/unit_tests/distributed/expert_parallel/moonep/`；系统测试见 `tests/system_tests/model/moonep/`（含 `edp > 1` 的绝对参考检查 `test_moonep_edp_ref.py`）。

## 模型结构要求

FSDPTurbo的EP路径要求experts模块持有**3D张量参数**，而非ModuleList形式的独立专家子模块。具体要求：

- experts模块需暴露`gate_up_proj`和`down_proj`两个3D张量参数，形状为`[num_experts, out_dim, in_dim]`。
- 2D堆叠格式的参数`[num_experts * out_dim, in_dim]`需通过`view(num_experts, -1, in_dim)`重塑为3D后才能用于grouped_matmul。
- **ModuleList形式专家不被支持**：逐个专家的Linear子模块无法直接参与EP的All-to-All分发与分组GEMM，需先转换为3D张量聚合结构。

`all2all`、`mc2`、`chunkmoe`、`allgather`和`mega_moe`共用的EP前向会在固定路由前将专家索引和权重从`[B,S,K]`展平为`[B*S,K]`。其中`K`为每个token选择的专家数。若传入全部`E`个专家的分数`[B,S,E]`且`E>K`，框架会按专家索引提取对应权重。

## 注意事项

- **并行度组合约束**：`expert_parallel_size`需能整除每层专家总数，且`expert_parallel_size × expert_fully_shard_parallel_size ≤ 总设备数`。
- **专家负载均衡**：训练中可观察路由分布（top-k选择的专家频率），若出现严重不均，可考虑调整模型侧路由温度，或使用`fixed_router`（调试手段：以固定均匀路由替代实际路由，避免负载不均带来的性能与精度问题，仅在`expert_parallel_size > 1`时生效）。
- **EFSDP**：当专家参数量较大时，开启`apply_efsdp_modules`对专家参数进一步做FSDP2全分片，降低单卡显存占用。
- **a2a同步点缓存**：`all2all`与`mc2` dispatcher在前向缓存a2a split sizes。激活重计算的重放路径直接复用缓存（跳过计数、EP all-gather与D2H同步），`mc2`的backward权重梯度GMM复用device侧每专家token总数作为`group_list`（免去host求和与pageable H2D同步）。由`distributed.ep_plan.reuse_dispatch_splits`控制（默认关闭），详见[激活重计算](recompute.md)。`ep_balance`开启时`all2all`路径的preprocess走负载均衡接口，不经过该缓存。

## 负载均衡接口

负载均衡的初始化、路由重排、冗余专家权重通信和梯度累加统一位于
`fsdp_turbo/distributed/expert_parallel/ep_balance/`。配置方式保持不变，
`enable_ep_balance` 当前支持 `all2all` 和 `allgather`。

- `initialize_ep_balance(module, ep_group, max_dup_experts_num)`：初始化模块的均衡策略，保留已有策略。
- `strategy.prepare_all2all(top_k_index)`：返回重排后的路由、permute 元数据和通信 splits。
- `strategy.prepare_allgather(top_k_index)`：返回已收集的路由、本地专家数（含重复槽位）和各专家 token 数。
- `EPBalanceWeights(strategy, gate_up_weights)`：保存本次 forward 的重复权重缓冲区，并启动 gate/up 权重通信。
  `strategy=None` 时直接返回原权重，不进行通信。

Dispatcher 只需要接收接口返回的变量，不直接访问 planner、executor 或注册 hook：

```python
balance = EPBalanceWeights(ep_balance_strategy, gate_up_weights)
# 原有 token dispatch / permute
# 等待 gate/up 权重，同时启动 down 权重通信
gate_up_weights = balance.prepare_gate_up(gate_up_weights, down_weights)
# 原有第一个 GEMM 和激活
down_weights = balance.prepare_down(down_weights)
# 原有第二个 GEMM
```

权重准备调用的位置决定通信与计算的重叠，不应将它们提前合并成一次同步调用。
重复专家梯度使用原有 executor 通信与累加接口，在每次 forward 的临时权重视图上回收，
然后传给原参数；不会反复向持久参数注册 hook。无 token 的 rank 也参与这一步。
策略在 `TrainingContext` 标记为 `BACKWARD` 时复用 forward 缓存的均衡方案与
AllGather 路由。当前训练入口尚未自动设置此状态，不能据此认定负载均衡与重计算的
端到端组合已经验证。

量化模块由第一次 `quantize_` 安装独立的 `experts_forward`。
`expert_parallel.py::get_experts_forward_fn` 只添加通信包装，
`dispatcher.py::experts_computation` 向该方法传入当前权重、激活和 down 权重准备回调。
具体调用和限制见[量化与专家并行的调用顺序](quantization.md#与专家并行的调用顺序)。

## MegaMoE

`dispatcher: mega_moe`通过[lueelu/DeepEP](https://github.com/lueelu/DeepEP)提供的`SymmBuffer`和`bf16_mega_moe`接口融合路由专家通信与BF16计算，支持FSDP训练。适用于<term>Ascend 950PR&950DT系列产品</term>。

通过训练YAML的顶层`ops.mega_moe`指定算子后端。省略时，NPU默认使用`ascendc`，CPU使用`eager`。EP初始化和`dispatch_op`读取同一份已注册的算子配置。初始化时根据设备和显式的`eager`配置准备通信资源，执行时由`dispatch_op`分发算子。参考路径使用普通集合通信收集输入和归约输出，不创建DeepEP通信窗口。融合训练请安装匹配的DeepEP组件，初始化后保持算子配置不变。

DeepSeek-V4.1示例在构建模型时调用`set_ops_backend_config`。通过FSDPTurbo组装模型时，各层共享同一运行时，训练结束后由`FSDPTurbo.close()`统一释放资源。

二次集成时，从`fsdp_turbo.distributed.expert_parallel.mega_moe`导入层描述、`create_mega_moe_runtime`和`run_mega_moe`。新接入模型的专家模块需为打包权重（`gate_up_proj`/`down_proj`参数）并暴露`hidden_dim`与`intermediate_size`标量，激活信息经`act_fn`/`limit`属性携带。若模型尚未注册算子配置，需在创建运行时前调用`set_ops_backend_config(config.ops)`。仅加载YAML不会更新注册表。各rank应在反向结束后、销毁进程组前调用`runtime.close()`。

**依赖安装**：在已配置好CANN、PyTorch和Torch-NPU的训练环境中，构建并安装DeepEP的MegaMoE组件：

```bash
source /path/to/cann/set_env.sh
git clone https://github.com/lueelu/DeepEP.git
cd DeepEP
export DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON
export DEEPEP_MEGAMOE_TIMER=OFF
PYTHON="$(command -v python)" bash experiments/megamoe/scripts/build.sh
```

脚本自动准备锁定版本的SHMEM/CATLASS，构建并安装wheel；也可通过`SHMEM_ROOT`和`CATLASS_ROOT`指定匹配的已有依赖。运行前按脚本输出设置`LD_LIBRARY_PATH`。环境与依赖要求见[DeepEP构建说明](https://github.com/lueelu/DeepEP/blob/main/docs/build.md)和[MegaMoE安装说明](https://github.com/lueelu/DeepEP/blob/main/experiments/megamoe/README.md#2-编译安装)。

多机训练时，各节点安装同一wheel并提供匹配的SHMEM运行库。已有启用MegaMoE的wheel时可直接安装，无需在每个节点拉取源码：

```bash
python -m pip install --force-reinstall --no-deps /path/to/ascend_deepep-*.whl
```

以下以8卡EP组和DeepSeek-V4.1为例。`distributed.expert_parallel_size`设置EP组的rank数，按计划使用的专家并行规模选择；`apply_modules`填写实际模型的专家模块路径：

```yaml
distributed:
  expert_parallel_size: 8
  ep_plan:
    apply_modules:
      - model.layers.{*}.ffn.experts
    dispatcher: mega_moe
    mega_moe_endpoint: tcp://auto:29742
    mega_moe_redispatch: false
    fixed_router: false
```

**MegaMoE配置项**：以下字段均位于`distributed.ep_plan`。

| 字段 | 默认值 | 说明 |
|--|--|--|
| `apply_modules` | `[]` | 按实际模型填写要替换的专家模块路径；接入不同模型时调整示例中的路径 |
| `dispatcher` | `all2all` | 需要融合专家通信与计算的BF16训练时设为`mega_moe`；分阶段执行基线可选`all2all` |
| `mega_moe_endpoint` | `tcp://auto:29742` | `auto`自动解析EP根rank地址，通常保留默认；端口冲突时可改为`tcp://auto:29842`；单EP组需固定地址时使用`tcp://<EP根rank的IPv4>:29742` |
| `mega_moe_redispatch` | `false` | 显存紧张时设为`true`，以额外反向通信和局部GMM1重算换取激活显存余量；显存充足时可保持默认，并对比目标配置的训练耗时 |
| `fixed_router` | `false` | 真实路由训练保持默认；调试或固定负载性能对照时设为`true`，使用固定轮询路由；开启Redispatch时复用其元数据 |

**使用约束：**

- EP规模为`2..1024`，专家总数能被EP规模整除；每rank本地专家数不超过32，总专家数不超过2048，top-k不超过32及总专家数。
- 专家激活支持SiLU/SwiGLU与SiTU-GLU（模型配置的`hidden_act`），框架无需新增配置项：硬截断`limit`与SiTU-GLU软限幅`(beta, linear_beta)`（`linear_beta`为0表示up分支线性）均由模型配置解析并随专家模块带入，框架在EP安装期从模块的`act_fn`/`limit`读取；SiTU-GLU要求DeepEP组件支持`activation='situglu'`。各层激活须一致。
- 专家权重为`gate_up_proj: [E,2I,H]`和`down_proj: [E,H,I]`（canonical布局），或Kimi的转置`[E,H,2I]`/`[E,I,H]`布局（框架自动转置为canonical）；各层专家布局一致，`H`和`I`为256的倍数，范围为`256..131072`。
- 各EP rank的每次输入token数相同且为`1..16384`，连续调用间保持固定长度；分块执行时应在路由前补齐或丢弃不足一块的尾部输入。通信窗口按实际输入形状自动分配。
- 专家量化和`enable_ep_balance`保持关闭，`SKIP_MOE_PAD_TOKENS=0`。
- 使用`memory.recompute_plan`自行选择重计算范围，开启Redispatch不会改写该配置。可以选择注意力、共享专家或不调用路由专家的方法。需要重计算整个MoE层时，请关闭`mega_moe_redispatch`。如果反向重放实际进入开启Redispatch的融合专家，框架会在再次发起专家通信前报错。
- 各EP成员应使用一致的梯度模式。在`torch.no_grad()`下跳过Redispatch元数据通信和输入快照。

**数值验证**

在已安装算子且设备空闲的环境中，使用以下命令分别检查EP开关组合和FSDP重新分片后的权重快照。EP矩阵至少需要2卡。FSDP验证需要至少4张卡且卡数为偶数，每组配置单独启动，原生FSDP使用`--fsdp native`。

```bash
torchrun --standalone --nproc-per-node=8 tests/system_tests/mega_moe_npu.py --matrix --routing both --output ep.json
torchrun --standalone --nproc-per-node=8 tests/system_tests/mega_moe_npu.py --activation situglu --output situ.json
torchrun --standalone --nproc-per-node=8 tests/system_tests/mega_moe_npu.py --fsdp custom --redispatch --shared-overlap --routing fixed --output fsdp.json
```

**共享专家重叠**

DeepSeek-V4.1的模型参数`enable_shared_expert_overlap`默认关闭。设为`true`后，MegaMoE在独立流上调用完整的共享专家，开启Redispatch时还可提前发起反向输入重建通信。启用共享专家分块时，`shared_expert_chunk_size`只控制共享分支的计算和重计算，路由分支仍须满足固定长度约束。

模型通过`shared_expert`传入共享专家。MegaMoE调用一次完整的共享分支，ChunkMoE分别在分发和合并阶段调用`project()`和`finish()`。使用ChunkMoE重叠时需设置`distributed.ep_plan.chunk_moe_recompute: false`。

使用本仓`examples/deepseek_v41/train.py`时，在`model.config_path`指定的模型JSON中加入或修改以下字段；未指定该路径时使用`model.model_name_or_path`目录下的`config.json`：

```json
{
  "enable_shared_expert_overlap": true
}
```
