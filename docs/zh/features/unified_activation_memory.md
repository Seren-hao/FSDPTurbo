# 统一激活值显存管理

统一激活值显存管理（Unified Activation Memory，UAM）组件用于管理训练时的激活值显存。目前以module为单位选择激活值的处理方式：`keep`、`offload`、`recompute`，未匹配作用域默认`keep`。UAM与具体训练框架解耦；在FSDPTurbo中通过配置uam_plan启用，训练代码无需修改。

## 启用方式

在训练配置中设置`memory.uam_plan`，无需修改训练循环。以下示例卸载MLP激活，并重计算Attention，同时卸载Attention的重计算输入：

```yaml
memory:
  uam_plan:
    config:
      host:
        chunk_bytes: "16 MB"
        pinned_pool:
          max_bytes: "64 GB"
          segment_bytes: "4 GB"
    offload:
      config:
        backend: cpu
        min_bytes: "0 MB"
      apply_modules:
        "model.layers.{*}.mlp": {}
    recompute:
      config:
        offload_inputs: true
        min_bytes: "0 MB"
      apply_modules:
        "model.layers.{*}.self_attn": {}
```

`memory.uam`可省略，由`uam_plan`启用；`uam: true`必须提供策略，`uam: false`不能同时提供`uam_plan`。`memory.uam`与`memory.recompute`、`memory.swap_activation`互斥，同时开启会在配置校验阶段报错。

策略分为`keep`、`offload`和`recompute`。`apply_modules`按`.`分段匹配，`{*}`匹配数字层号，`{0-3}`匹配指定层号范围，`*`匹配任意单段。规则作用于整个子树；最近的祖先作用域优先，未匹配时使用`keep`。`**`仅作为全局兜底；同层级规则的策略、`min_bytes`或重计算选项冲突时报错。策略段的`config`提供默认值，可在单个模块条目中覆盖。

## 配置与调优

以下路径相对于`memory.uam_plan`，省略时使用默认值：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `config.keep_last_layer` | `1` | 末尾常驻层数，`0`关闭；这些层内显式重计算规则仍然生效 |
| `config.prefetch_distance` | `1` | 反向按层提前预取的距离，`0`关闭；未预取或预取失败时按需取回 |
| `config.discard_timing` | `layer_end` | 本层结束时提交剩余激活；`forward_end`延后至前向结束，`never`保留原值 |
| `config.host.chunk_bytes` | `"16 MB"` | 在模块退出时检查是否达到提交阈值，支持带单位的整数字符串，数值形式按MB计；`0`按激活单独成组，`"max"`按层成组 |
| `config.host.allow_pageable` | `false` | pin内存不足时允许整组退化为普通主机内存，否则保持激活常驻；普通主机内存也不足时常驻 |
| `config.host.pinned_pool.max_bytes` | `"64 GB"` | 各device训练进程独立配置的pin池大小，按需申请，不跨卡共享 |
| `config.host.pinned_pool.segment_bytes` | `"4 GB"` | 常规segment大小，必须为正且不超过pin池总大小 |
| `offload.config.backend` | `cpu` | 卸载后端，可选`cpu`或`host`，两者等价 |
| `offload.config.min_bytes` | `"0 MB"` | 按共享storage有效窗口筛选卸载，小于阈值的窗口及其关联激活保持常驻 |
| `recompute.config.with_output` | `false` | 默认只重建模块内部激活，边界输出按下游的keep/offload策略保存。设为`true`时，同时重建被下游依赖的模块边界输出 |
| `recompute.config.early_stop` | `false` | 完整重算模块；设为`true`时允许在所需中间激活恢复后提前结束重算 |
| `recompute.config.offload_inputs` | `false` | 尝试将重计算所需的模块输入卸载到Host；不需要输入卸载时保持`false` |
| `recompute.config.min_bytes` | `"0 MB"` | 重计算输入卸载的大小门限，仅在`offload_inputs: true`时生效，不控制模块是否重计算 |

`min_bytes`、`chunk_bytes`、`max_bytes`和`segment_bytes`支持`Bytes`、`KB`、`MB`和`GB`，按1024进制换算。**不带单位的整数按MB计**。例如，`min_bytes: 1`、`min_bytes: "1 MB"`、`min_bytes: "1024 KB"`和`min_bytes: "1048576 Bytes"`等价。`min_bytes`为零时不按大小过滤。pin池的两个容量字段必须为正。

Host卸载保留各张量的shape、stride和dtype，支持同一step内混合dtype。分批和预取提供重叠机会，不能保证传输被计算完全掩盖。

同一时刻只支持一个持有Host激活的前向。上一个前向的反向完成并释放激活前再次前向会报错；需要多次前向的场景应先完成对应反向。

重计算输入卸载共用Host的pin池预算、组批与预取配置；末尾常驻层的输入，以及未满足卸载门限或无法分配Host缓冲的输入，仍保留在设备上。模块输入及其共享内存视图在对应反向完成前不可原地修改；外部持续持有输入引用时，即使已卸载也可能无法释放其设备存储。

只使用重计算且不卸载输入时，保持`offload_inputs: false`，无需配置Host组批、预取或pin池参数。

不需要边界输出重建、希望尽早结束重算时，设置`with_output: false`和`early_stop: true`；启用输出重建时，重算需要执行到边界输出的保存点。

## 独立接入

独立策略文件使用上述`uam_plan`内的结构。Manager默认使用fnmatch通配符；下面显式传入FSDPTurbo的扩展匹配器，以复用`{*}`和`{0-3}`语法。模型路径按实际结构调整：

```python
from fsdp_turbo.memory.unified_activation_memory import UnifiedActivationManager
from fsdp_turbo.utils.str_match import module_name_match

manager = UnifiedActivationManager.from_yaml("uam_policy.yaml", model=model, matcher=module_name_match)
try:
    ...  # Existing forward/backward training loop.
finally:
    manager.close()
```

`close()`移除hook并等待相关搬运完成；同步失败时，可在设备恢复后再次调用。

在NPU上独立接入时，需先调用`set_accelerator_compatible()`安装设备RNG代理（`from fsdp_turbo.utils.device import set_accelerator_compatible`）；否则包含重计算区域skipregion的模型会在捕获设备RNG时报错。

模型若在进程级保存跨层共享状态，可为`recompute_context`传入replay上下文工厂：工厂在每次checkpoint的原始前向以被重算模块为参数调用，返回对象需可重复进入，重算时重新进入。

## 策略、作用域与特性

`uam_plan`按策略分组（`keep`、`offload`、`recompute`）。`apply_modules`的每个key是一个作用域，按`.`分段匹配并作用于其子模块；模块的实际策略由最近的祖先作用域决定，未命中时使用`keep`。`**`表示全局兜底，优先级最低。

- 同一模块命中同层级且策略、`min_bytes`或重计算选项不同的多个作用域时会报错。
- 不支持重计算区域内再次嵌套重计算。
- 支持在重计算区域内为子模块配置`keep`或`offload`。子模块按自身策略保存反向数据，父区域重算时复用其输出，不再次执行该子模块的forward主体；也支持父模块卸载、子模块重计算。
- 保存子模块不能原地修改输入，其边界输出在本次反向前也不能原地修改；不满足时会报错。包含这类子模块的计算图按一次反向使用。
- 重计算模块的输出可正常使用。`with_output: true`时，下游保存同一个输出Tensor会使用生产者的重建结果；`false`时按下游模块的策略保存。新建的输出视图按下游策略管理；两种模式都不可在反向前原地修改已保存的数据。
- 重计算模块的前向应可安全重复执行，避免依赖只执行一次的外部副作用。
- 重计算使用PyTorch原生非重入checkpoint，重算时自动恢复前向的RNG与autocast状态；模型侧跨层共享状态由接入方通过`recompute_context`注入的replay上下文恢复。
- `with_output: true`时，下游算子反向需要使用重计算模块的边界输出时会触发上游checkpoint重放，若重计算区域包含EP等集合通信，不同rank对边界输出的捕获和使用情况可能存在差异，重放时机脱离原生autograd的反向执行顺序，导致跨Rank集合通信顺序不一致，造成集合通信超时或静默梯度错误等。含集合通信的区域不要直接重算，可将含通信子模块配置为`keep`或`offload`策略，或只对不含集合通信的模块开启重计算；同时保持`recompute.config.early_stop`为`false`（默认值），完整重放至函数末尾。
- `min_bytes`按共享storage有效窗口大小筛选Host卸载，小于阈值的窗口及其关联激活保持常驻。
- `discard_timing`可取`layer_end`、`forward_end`、`never`；`never`表示保留设备端原激活。
- `keep_last_layer`控制末尾保持常驻的层数，默认`1`；层内显式配置的重计算规则仍然生效。
