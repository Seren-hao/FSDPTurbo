# 路由重放

## 特性说明

MoE模型在强化学习后训练场景下，推理引擎与训练框架之间可能因算子实现或数值舍入差异出现专家路由不一致，导致策略KL散度放大或训练不稳定。Rollout Routing Replay通过在训练前向及激活重计算阶段复用推理侧记录的专家索引，同时保持路由权重对当前路由器输出logits可微，从而消除训练与推理之间的MoE路由偏差。

`fsdp_turbo.rl_accelerate.router_replay`提供显式可控的Rollout Routing Replay框架，具有以下特点：

- **显式调用与无隐式算子拦截**：通过根模块`forward_pre_hook`消费`routed_experts`入参，不要求模型`forward`声明额外参数；路由器在选出原生专家索引后显式调用`resolve_router_replay(native_indices)`并基于返回索引重新`gather`权重，避免全局拦截`torch.topk`带来的误匹配风险，同时兼容`softmax`、`sigmoid+bias`、分组top-k及自定义融合门控算子。
- **显式模块匹配与静态层号映射**：与`ep_plan`、`recompute_plan`等特性一致，由用户通过`apply_modules`显式指定需要接管的主干路由器或MoE模块；静态绑定每个目标的解码层索引（`layer_idx`）与MoE序号（`moe_idx`），路由器内调用`resolve_router_replay(native_indices)`时无需手动传递层号，同时支持全层槽位索引（自动跳过前部Dense层）与仅MoE层紧凑槽位索引。
- **安全回退与快速失败**：任何包含负值哨兵（`<0`）的token行、以及在`top_k>1`时包含重复专家ID的行（例如推理引擎未录制的序列末位token、多轮tool-call未录制区段及填充样本产生的全0行）均在设备侧自动回退至模型原生路由，零D2H同步开销；激活后若目标模块未调用`resolve_router_replay()`，立即抛出明确异常，杜绝静默失效。
- **兼容激活重计算与并行切分**：重放状态按静态层号幂等索引，在`torch.utils.checkpoint`（`use_reentrant=True/False`）及FSDPTurbo`recompute_modules`反向重计算期间保持一致；在多模态模型等embedding之后才切分序列的CP/Ulysses（连续或zigzag）场景下，路由器内的控制器会自动按本rank分片切片。

## 配置说明

在YAML配置或`FSDPTurboConfig.rl_accelerate.router_replay_plan`中配置`RouterReplayPlanConfig`：

```yaml
rl_accelerate:
  router_replay_plan:
    mode: "rollout_routing_replay"   # 可选 "disabled"（默认）或 "rollout_routing_replay"
    apply_modules:                   # 启用时必填，使用module_name_match模式指定目标路由器或MoE模块
      - "model.layers.{*}.mlp.gate"  # 若resolve_router_replay写在父级MoE中，请指定父级MoE如 "model.layers.{*}.mlp"
    num_experts: 128                 # 启用时必填，每层MoE的全局路由专家总数（正整数）
```

配置约束（在`FSDPTurboConfig.__post_init__`中校验）：

- `mode`仅支持`"disabled"`与`"rollout_routing_replay"`。
- `mode`为`"rollout_routing_replay"`时，`apply_modules`必须为非空字符串列表、`num_experts`必须为正整数，且不能与`distributed.ep_plan.fixed_router: true`或`memory.chunk_batch: true`同时开启。

## 模型接入方式

在目标路由器或MoE模块的`forward`中显式调用`resolve_router_replay`替换专家索引，并用返回的索引从可微路由分数中`gather`权重：

```python
from fsdp_turbo.rl_accelerate.router_replay import resolve_router_replay

class CustomMoERouter(nn.Module):
    def forward(self, hidden_states):
        scores = self.compute_scores(hidden_states)
        native_indices = self.select_topk(scores, k=self.top_k)
        # 在apply_modules包装的目标模块内部可省略layer_idx，自动读取当前层静态层号；也可显式传入layer_idx
        selected_experts = resolve_router_replay(native_indices)
        weights = scores.gather(-1, selected_experts)
        return weights, selected_experts
```

## 训练调用方式

通过`FSDPTurbo(config, model)`完成并行与Rollout Routing Replay装配后，直接向模型传入`routed_experts`关键字参数即可：

```python
from fsdp_turbo.fsdp_turbo import FSDPTurbo

turbo = FSDPTurbo(config, model)
# routed_experts形状为4D张量[batch, seq, num_layers, top_k]。
# 取值<0的行，以及top_k>1时包含重复ID的行（如未录制全0行），自动回退至模型原生路由。
outputs = turbo.model(input_ids=input_ids, attention_mask=attention_mask, routed_experts=routed_experts)

# 不传routed_experts或传入None时自动关闭本次前向的重放，走原生路由。
ref_outputs = turbo.model(input_ids=input_ids, attention_mask=attention_mask)
```

若训练循环在step结束时显式释放缓存，可调用`turbo.on_step_end()`。

## 注意事项

- 当`top_k == 1`时，单专家槽位无法通过“重复专家ID”区分未录制全0行与合法专家0，此时调用方须使用`-1`显式标记未录制位置。
- 当`mode: "rollout_routing_replay"`与激活重计算联用时，请通过`FSDPTurbo`统一装配（`apply_router_replay_modules`位于`apply_recompute_modules`之前），将`router_replay_plan.apply_modules`配在调用`resolve_router_replay`的最内层路由模块（如`mlp.gate`）并将重计算配在其同层或外层（如`model.layers.{*}`）；多次前向后再合并反向的重计算场景须配合`recompute_modules`使用，原生`torch.utils.checkpoint`仅支持单次前向后立即反向的常规流程。
- 在多模态模型等post-embedding CP场景下，4D张量`routed_experts`的序列长度须对齐到`cp_size`（zigzag布局为`2*cp_size`）的整数倍。
