<!--
Copyright 2026 Huawei Technologies Co., Ltd.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Flash attention接口

| 接口                             | 支持输入类型                                          | 返回值                                                           | 使用场景                                           |
| ------------------------------ | ----------------------------------------------- | ------------------------------------------------------------- | ---------------------------------------------- |
| `flash_attention`              | BSH、SBH、BNSD、BSND、TND；TND需累计终点                  | 七元组：同输入布局的output、softmax max/sum、保留空Tensor、seed、offset、numels | 此接口为torch\_npu.npu\_fusion\_attention的原生转发接口   |
| `transformers_flash_attention` | BNSD；显式1TND`[1,T,N,D]`（见下方说明）；不直接接受三维TND或通用BSND | `(output, None)`；BNSD输入返回BSND，1TND输入返回`[1,T,N,D]`             | 需要遵循Transformers attention回调签名和二元组返回协议的调用方     |
| `causal_flash_attention`       | BNSD，Q与KV长度可不同                                  | BNSD输出Tensor                                                  | 仅需attention输出、通过因果开关控制可见范围，或需要短Q对长KV前缀右下对齐的调用方 |

1TND扩展目前仅ascendc支持，eager按BNSD计算；此处保留原实现，不改变后端支持范围。

LongCat-2.5视觉窗口使用BSND布局，`atten_mask`中跨窗口的位置为True。非BF16输入或头维度超过512时，模型使用PyTorch SDPA计算窗口内注意力。

B=batch，N=head数，S=序列长度，D=head维度，H=N×D，T=packed token总数。模型负责GQA准备、padding和输出裁剪等模型策略。

## flash\_attention

接口参考：[`torch_npu.npu_fusion_attention`](https://gitcode.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_fusion_attention.md)

必填参数：

| 参数                          | 说明                                 |
| --------------------------- | ---------------------------------- |
| `query, key, value: Tensor` | 按`input_layout`组织的Q/K/V；支持匹配头数或GQA |
| `head_num: int`             | Q的head数                            |
| `input_layout: str`         | `BSH`、`SBH`、`BNSD`、`BSND`或`TND`    |

可选参数：

| 参数（默认值）                                             | 说明                                                   |
| --------------------------------------------------- | ---------------------------------------------------- |
| `scale=1.0`                                         | QK缩放系数；常用`D**-0.5`需显式传入                              |
| `keep_prob=1.0`                                     | dropout保留概率，取值`(0,1]`                                |
| `atten_mask=None`                                   | bool/uint8屏蔽mask，True/1表示排除；格式由稀疏模式决定                |
| `pse=None`                                          | 位置偏置，计算顺序为`scale*(QKᵀ+pse)`                          |
| `padding_mask=None`                                 | 原生保留参数，目前仅支持None                                     |
| `sparse_mode=0`                                     | 0/1为显式mask，2为左上因果，3为右下因果，4为窗口，5/6为prefix，7/8为TND外切模式 |
| `pre_tockens=2147483647`, `next_tockens=2147483647` | 前后窗口大小；参数拼写沿用原生接口                                    |
| `prefix=None`                                       | prefix模式下各batch的前缀长度列表                               |
| `actual_seq_qlen=None`, `actual_seq_kvlen=None`     | TND各段累计终点，列表/元组，不带起始零；Q/K可不同                         |
| `inner_precise=0`                                   | 原生精度/无效行处理模式                                         |
| `softmax_layout=""`                                 | TND统计默认按段内NTD存储；设为`"TND"`时使用TND顺序                    |
| `sink=None`                                         | 参与softmax归一化的attention sink Tensor                   |
| `dropout_mask=None`                                 | 外部打包dropout位掩码Tensor                                 |
| `seed=0`, `offset=0`                                | ascendc原生随机参数；eager内部dropout只接受默认值，外部mask时仅作元数据      |
| `gen_mask_parallel=True`, `sync=False`              | 原生mask生成流及同步选项；eager按当前流执行，sync可同步加速设备               |

返回`(output, softmax_max, softmax_sum, softmax_out, seed, offset, numels)`。

## transformers\_flash\_attention

```python
transformers_flash_attention(
    module, query, key, value, attention_mask=None,
    *, scaling=None, dropout=0.0, is_causal=True, **kwargs,
) -> (output, None)
```

| 参数                    | 说明                                                                                         |
| --------------------- | ------------------------------------------------------------------------------------------ |
| `module`              | attention模块；eager读取`num_key_value_groups`和`training`                                       |
| `query, key, value`   | eager只支持BNSD；ascendc支持BNSD及显式1TND，详见上表                                                     |
| `attention_mask=None` | 通常为4维浮点加性mask；ascendc将负值转成屏蔽位，因果模式需符合原生压缩mask格式                                            |
| `scaling=None`        | 缩放系数，默认`D**-0.5`                                                                           |
| `dropout=0.0`         | 丢弃概率；eager仅训练时生效，ascendc直接使用                                                               |
| `is_causal=True`      | 无显式mask时，eager为左上因果；ascendc为右下因果                                                           |
| `**kwargs`            | ascendc处理`input_layout="1TND"`及`cu_seq_lens_q/cu_seq_lens_k`（含起始零的累计长度）；eager保留原行为，不处理这些扩展 |

返回`(output, None)`，BNSD路径输出BSND，ascendc的1TND路径输出`[1,T,N,D]`

## causal\_flash\_attention

```python
causal_flash_attention(
    query, key, value, *, scaling=None, dropout=0.0, is_causal=True,
) -> Tensor
```

| 参数                  | 说明                                           |
| ------------------- | -------------------------------------------- |
| `query, key, value` | BNSD Tensor，头数及head维度匹配，Q与KV长度可不同            |
| `scaling=None`      | 缩放系数，默认`D**-0.5`                             |
| `dropout=0.0`       | 丢弃概率，由调用方控制训练/推理时取值                          |
| `is_causal=True`    | 右下因果：Q位置i可见KV位置`j<=i+Sk-Sq`；False为全attention |

仅返回BNSD输出，不接受外部mask、packed端点或统计量选项。eager使用SDPA及其`dropout_p`；ascendc使用原生因果模式。通用eager使用`F.dropout`，TND按有效分段依次调用
