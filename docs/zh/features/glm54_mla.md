# GLM54训练侧MLA精度对齐

GLM54的BSND注意力在未命中融合内核时默认使用吸收式MLA。训练侧将键投影吸收到Query中，将值投影放在注意力聚合后。普通低精度输入的QK、Softmax和潜向量聚合使用FP32，聚合结果转回输入精度。双循环沿用首轮Top-K和本轮滑动窗口，两个KV库共享同一次Softmax。

在构造模型前将文本配置的`align_mla`设为`False`可对照展开式计算。两条路径都使用旋转后的Query。已有融合SFA、16K融合SMLA和打包TND的分发保持不变。长序列按Query分块并在反向重算，计算量仍随序列长度平方增长。

通过`tests/unit_tests/models/test_glm54_alignment.py`对照双精度展开式前向及梯度，并检查全屏蔽行。

## 残差加法与RMSNorm融合

文本模型默认启用`use_fused_add_norm`。相邻解码层传递MLP更新和残差，下一层的输入归一化、注意力后归一化以及末尾归一化使用`add_rms_norm`。序列起点和门控混合后的首层只有一个输入，仍执行普通RMSNorm。进入循环门控前先合并残差。

反向使用归一化前的两个输入和正向保存的逆均方根，累加归一化输出与残差输出的梯度。FSDPTurbo非重入重算支持跨层传递。显式请求隐藏状态或打开Transformers模型自身的梯度检查点时保留层间单张量接口，此时仅融合注意力后的残差加法和归一化。

在构造模型前将文本配置的`use_fused_add_norm`设为`False`可恢复独立加法与归一化。回归测试位于`tests/unit_tests/models/test_glm54_add_norm.py`。

### Add+RMSNorm融合反向

在NPU上，BF16输入与BF16权重、隐藏维度6144的常规一阶反向默认选择`add_rms_norm_backward`的Triton实现。主核以FP32重建未舍入的残差和，计算归一化梯度，叠加可选的残差分支梯度，写出两路输入共享的梯度和64组局部权重梯度。第二个核按固定顺序归约权重梯度。临时归约区为1.5MiB。仅残差输出参与损失时直接返回上游梯度。

未安装Triton、其他隐藏维度或非BF16输入时默认走原有的PyTorch公式。可在模型初始化前将算子配置`add_rms_norm_backward`设为`eager`，单独关闭反向融合，前向保持不变。

### MoE与Indexer的BF16舍入

BF16训练默认在普通路由或路由重放选定专家后，对归一化概率做一次BF16舍入，再转回FP32参与专家加权。合并后仅对路由专家输出乘以`routed_scaling_factor`，最后加共享专家输出。非BF16路径保留原缩放位置。

Indexer的`weights_proj`保留原计算方式。BF16输入时，投影输出先舍入到BF16，再转回FP32进行头数和注意力缩放。两处类型转换均使用PyTorch自动微分。回归测试见`tests/unit_tests/models/test_glm54_alignment.py`。

### Q/KV A合并投影与O投影归约

GLM54训练的普通序列和打包序列共用两条BF16投影路径。模型仍保存独立的`q_a_proj`和`kv_a_proj_with_mqa`参数，前向沿输出通道拼接后执行一次线性投影。自动微分将梯度切回原参数。设置文本配置`align_qkv_a=False`可恢复独立投影。

O投影默认模拟四个注意力分片。通过批量矩阵乘法计算局部结果，再以BF16按`(0+2)+(1+3)`的顺序归约。反向将同一上游梯度传给各分片，直接用完整矩阵计算输入和权重梯度。此路径不发起额外的跨卡通信。设置`enable_rollout_o_proj_alignment=False`可恢复完整投影。若指定推理并行参数，仅在`rollout_tp_size == 4 * rollout_attn_dp_size * rollout_attn_cp_size`时启用。未指定时按四分片处理。

两项优化均针对同类型的BF16输入与无偏置普通线性层。分布式张量权重、带偏置或定制线性层保留原模块调用。合并投影会临时拼接权重，非重算训练时该权重可能保留至反向。
