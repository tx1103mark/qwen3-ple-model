# qwen3-ple-model

将 Gemma 4 中的 per-layer embedding / per-layer input 结构迁移到 Qwen3，并评估它在继续预训练与指令微调中的收益、风险和工程可行性。

## Overview

这个仓库的核心目标不是重新设计一套新模型，而是在尽量保留 Qwen3 主干结构的前提下，把 Gemma 4 的 per-layer embedding 机制移植到 Qwen3 文本模型中，验证下面这个研究问题：

> 在 Qwen3 上增加一条 layer-wise 辅助输入通路，能否提升模型继续训练阶段的适应速度、表示能力和任务可塑性？

当前仓库主要围绕以下内容展开：

- `modeling_gemma4.py`：Gemma 4 参考实现，用于对照 PLE 结构设计
- `modeling_qwen3.py`：Qwen3 + PLE 主实现
- `configuration_qwen3.py`：Qwen3 配置扩展
- `qwen3-0.6b/`：本地 Qwen3 配置样例
- `test_ple.py`：最小单测，验证 PLE 路径能训练、能反传、能规避已知坑

## What Is Per-Layer Embedding

per-layer embedding 可以理解为一条额外的、按层注入的输入支路。和普通 token embedding 只在输入层参与一次不同，PLE 会：

- 根据 `input_ids` 为每个 token 生成一组按 layer 划分的辅助表示
- 将主干 `inputs_embeds` 投影到 per-layer 空间
- 在每个 decoder layer 内，通过 gate + activation + projection 把这路信息重新注入隐藏状态

迁移到 Qwen3 后，当前实现大致对应以下流程：

```text
input_ids
  -> token embedding
  -> per-layer embedding table
  -> per-layer projection from inputs_embeds
  -> layer-wise gated fusion inside every decoder layer
  -> final hidden states / logits
```

## Current Status

当前已经完成的核心改动包括：

- 在 `Qwen3Config` 中增加 PLE 配置项
  - `hidden_size_per_layer_input`
  - `vocab_size_per_layer_input`
  - `attention_bias`
- 在 `Qwen3Model` 中增加
  - `embed_tokens_per_layer`
  - `per_layer_model_projection`
  - `per_layer_projection_norm`
- 在 `Qwen3DecoderLayer` 中增加
  - `per_layer_input_gate`
  - `per_layer_projection`
  - `post_per_layer_input_norm`
- 在训练路径中补充稳定性保护
  - gradient checkpointing 训练时自动关闭 `use_cache`
  - 开启 PLE 时，`inputs_embeds` 路径必须显式提供 `input_ids` 或 `per_layer_inputs`
  - 默认拒绝左填充 batch 的自动 `position_ids` 推导，避免 RoPE 位置错位

## Why This Project Matters

把 Gemma 4 的 PLE 结构移植到 Qwen3，潜在价值主要在 3 个方面：

- 表达能力增强  
  额外输入不是一次性注入，而是在每层持续参与计算，理论上更容易保留条件信息。

- 继续训练适应性增强  
  在 continued pretraining 中，模型可能更快吸收领域术语、模板结构和局部分布特征。

- 可扩展接口更丰富  
  后续如果要支持软提示、特殊 token 强化、结构化条件或多模态映射，per-layer 输入会比单次 embedding 注入更灵活。

## Potential Benefits of Continued Training

如果基于当前结构继续做 pretrain / continued pretraining / SFT，可能获得以下收益。

### 1. 更快适应新领域

对于代码、金融、法律、医学、企业知识库等数据，模型需要重新学习：

- 高频术语
- 固定模板
- 特定上下文依赖
- 新的格式约束

PLE 有机会让这些特征在深层网络中保持得更稳定，而不是只依赖输入层 embedding 的初始注入。

### 2. 更强的层级条件注入

某些信息如果只在 embedding 层出现一次，随着层数加深可能被逐步“洗掉”。PLE 通过 layer-wise 注入，理论上更适合：

- 持续强化某类 token 信号
- 引入结构化控制信息
- 在深层维持任务条件

### 3. 更好的训练效率上限

如果新增的收益主要来自 PLE 支路，而不是整个主干都发生大幅漂移，那么在同样训练预算下，可能出现：

- 更快收敛
- 更低验证 perplexity
- 对中小规模继续训练更友好

### 4. 为后续扩展留接口

即使这次实验最终收益有限，PLE 结构本身也可能成为后续能力扩展的基础设施，例如：

- soft prompt / learned prompt 注入
- 多模态 token 对齐
- 任务路由信号
- 特定 domain tag 的深层控制

## Risks of Continued Training

继续训练的收益并不是免费的，PLE 同时会引入新的结构风险。

### 1. 训练稳定性风险

新增 gate、projection 和 per-layer embedding 会改变残差流统计特性，可能导致：

- early-stage loss 抖动更大
- 梯度局部放大或塌缩
- 模型过早依赖新增分支

如果初始化、学习率、warmup、weight decay 设置不合适，这类风险比原版 Qwen3 更明显。

### 2. 过拟合和负迁移风险

如果继续训练数据不够大、分布过窄，PLE 可能更容易记住局部模式，结果是：

- 领域指标提升
- 通用能力下降
- 指令跟随、常识、长尾知识退化

这意味着“领域收益”不一定等于“整体收益”。

### 3. 原始 checkpoint 分布被扰动

Qwen3 原始权重不是在 PLE 假设下训练出来的。新增层级输入通道之后：

- 原有层间分工可能被打乱
- 某些层可能过度依赖新分支
- 原模型最优平衡点可能被破坏

所以更准确地说，这是一种结构继续训练实验，而不是无损增强。

### 4. 工程兼容性风险

当前实现优先支持标准文本训练路径：

- `input_ids`
- `use_cache=False` during training
- right padding

如果要进一步支持：

- 仅 `inputs_embeds`
- left padding
- 多模态输入合并
- 更复杂的生成缓存路径

还需要单独验证。

### 5. 参数量与显存开销上升

PLE 会引入额外：

- embedding 参数
- 每层 gate / projection 参数
- 中间 per-layer activation tensor

因此相比原版 Qwen3，会增加：

- 参数量
- 激活显存
- 训练耗时
- 反向传播开销

如果实验目标很强调性价比，这部分成本必须和收益一起评估。

## Repository Layout

```text
.
|-- configuration_qwen3.py   # Qwen3 config extension for PLE
|-- modeling_gemma4.py       # Gemma4 reference implementation
|-- modeling_qwen3.py        # Qwen3 implementation with PLE
|-- qwen3-0.6b/              # local config checkpoint assets
|-- data/                    # place train/valid text files here
|-- experiments/configs/     # baseline and PLE experiment templates
|-- train.py                 # minimal continued pretraining entrypoint
`-- test_ple.py              # focused unit tests for the training path
```

## Quick Start

### 1. Environment

当前仓库没有锁定完整依赖文件，最小可运行环境建议至少包含：

- Python 3.9+
- PyTorch
- Transformers

一个常见的安装方式如下：

```bash
pip install torch transformers
```

如果你后续要接训练脚本，通常还会需要：

```bash
pip install datasets accelerate sentencepiece
```

说明：

- 仓库当前已在本地通过 `python -m unittest test_ple.py` 验证最小单测
- 控制台里出现的 Python 3.9 FutureWarning 不影响当前 PLE 单测结果，但长期建议升级到 Python 3.10+

### 2. Run the Minimal Tests

```bash
python -m unittest test_ple.py
```

当前测试覆盖：

- PLE 参数参与反向传播
- gradient checkpointing 训练时自动关闭 cache
- `inputs_embeds` 路径的输入约束
- 显式 `per_layer_inputs` 的前向可用性
- left padding 的保护性报错

### 3. Minimal Usage Example

```python
import torch

from configuration_qwen3 import Qwen3Config
from modeling_qwen3 import Qwen3ForCausalLM

config = Qwen3Config(
    vocab_size=151936,
    hidden_size=1024,
    intermediate_size=3072,
    num_hidden_layers=28,
    num_attention_heads=16,
    num_key_value_heads=8,
    attention_bias=False,
    hidden_size_per_layer_input=64,
    vocab_size_per_layer_input=151936,
)

model = Qwen3ForCausalLM(config)
model.train()

input_ids = torch.randint(0, config.vocab_size, (2, 128))
labels = input_ids.clone()

outputs = model(
    input_ids=input_ids,
    labels=labels,
    use_cache=False,
)

loss = outputs.loss
loss.backward()
```

### 4. Continued Pretraining Recommendations

当前更推荐的继续训练方式：

- 使用 `input_ids` 作为主入口
- 训练时显式设 `use_cache=False`
- 开启 gradient checkpointing 时保持默认自动关 cache
- tokenizer / collator 默认使用 right padding
- 先做 continued pretraining，再决定是否做 SFT
- 每次实验都与原版 Qwen3 基线严格对照

### 5. Minimal Training Script

仓库现在提供了一个最小可跑的 continued pretraining 脚本：`train.py`。

它的定位是：

- 给当前 Qwen3 + PLE 结构一个最小训练入口
- 优先支持纯文本 continued pretraining
- 使用 right padding 和 `use_cache=False` 的安全默认值
- 允许从已有本地 checkpoint 加载原版 Qwen3 权重，再为新增 PLE 参数做随机初始化

支持的数据格式：

- `.txt`：每行一条训练文本
- `.jsonl`：每行一个 JSON，对象中包含 `text` 字段

一个最小命令示例如下：

```bash
python train.py ^
  --train-file data\train.txt ^
  --tokenizer-path path\to\tokenizer ^
  --config-path qwen3-0.6b\config.json ^
  --output-dir outputs ^
  --hidden-size-per-layer-input 64 ^
  --batch-size 1 ^
  --gradient-accumulation-steps 8 ^
  --max-length 512 ^
  --learning-rate 2e-5 ^
  --gradient-checkpointing ^
  --shuffle
```

如果你已经有本地 Qwen3 权重目录，可以改成：

```bash
python train.py ^
  --train-file data\train.jsonl ^
  --tokenizer-path path\to\tokenizer ^
  --model-path path\to\qwen3-checkpoint ^
  --output-dir outputs ^
  --hidden-size-per-layer-input 64 ^
  --gradient-checkpointing ^
  --shuffle
```

说明：

- `--model-path` 会尽量加载已有 Qwen3 权重，并为新增的 PLE 参数保留随机初始化
- `--config-path` 适合只做结构验证或从配置随机初始化
- tokenizer 需要你自己提供本地路径或可访问的模型标识；仓库当前没有附带完整 tokenizer 文件
- 当前脚本是“最小训练脚本”，不是完整生产训练框架，不包含分布式训练、评测、断点恢复策略细化等能力

### 6. Validation, Perplexity, and Best Checkpoint

`train.py` 现在还支持最小验证流程：

- `--eval-file`：提供验证集
- `--eval-every`：每 N 个 optimizer step 做一次验证
- 自动输出 validation loss 和 perplexity
- 自动把当前最优验证结果保存到 `output_dir/best`
- 所有训练/验证记录会追加到 `output_dir/metrics.jsonl`

示例：

```bash
python train.py ^
  --train-file data\train.jsonl ^
  --eval-file data\valid.jsonl ^
  --tokenizer-path path\to\tokenizer ^
  --model-path path\to\qwen3-checkpoint ^
  --output-dir outputs\exp1 ^
  --hidden-size-per-layer-input 64 ^
  --eval-every 50 ^
  --save-every 200 ^
  --gradient-checkpointing ^
  --shuffle
```

输出目录中最常见的内容会是：

- `final/`：训练结束时的最终 checkpoint
- `best/`：验证集 loss 最优的 checkpoint
- `checkpoint-*/`：按步数保存的阶段性 checkpoint
- `metrics.jsonl`：训练和验证日志

### 7. Freeze-Only PLE Ablation

如果你想先验证“新增 PLE 分支本身有没有价值”，而不想一开始就全量更新 Qwen3 主干，可以开启：

```bash
--train-new-params-only
```

这个选项会冻结原版 Qwen3 主干参数，只训练：

- `embed_tokens_per_layer`
- `per_layer_model_projection`
- `per_layer_projection_norm`
- 每层的 `per_layer_input_gate`
- 每层的 `per_layer_projection`
- 每层的 `post_per_layer_input_norm`

这很适合做最小 ablation：

- Baseline: 原版 Qwen3
- PLE-frozen-backbone: 只训新增 PLE 参数
- PLE-full-finetune: 全量继续训练

### 8. PowerShell Helper

为了方便在 Windows / PowerShell 下快速启动实验，仓库还提供了 `run_train.ps1`。

例如：

```powershell
.\run_train.ps1 `
  -TrainFile data\train.jsonl `
  -EvalFile data\valid.jsonl `
  -TokenizerPath path\to\tokenizer `
  -ModelPath path\to\qwen3-checkpoint `
  -OutputDir outputs\exp1 `
  -PleDim 64 `
  -EvalEvery 50 `
  -GradientCheckpointing `
  -Shuffle
```

它本质上只是对 `train.py` 的参数做了一层包装，方便复现实验，不改变训练逻辑。

### 9. Resume and Early Stop

`train.py` 还支持最小化的继续跑和早停控制：

- `--resume-from outputs\exp1`
- `--early-stop-patience 3`

恢复运行时会读取：

- `trainer_state.json`
- `optimizer.pt`
- `scheduler.pt`

并在当前输出目录继续写：

- `metrics.jsonl`
- `summary.json`

`summary.json` 会记录这次 run 的关键收尾信息，例如：

- final step
- best eval loss
- stop reason
- 是否只训练 PLE 参数

### 10. Experiment Templates

仓库现在附带了几份最小实验模板，放在 `experiments/configs/`：

- `baseline.example.json`
- `ple-full.example.json`
- `ple-frozen.example.json`

建议至少做这三组对照：

- Baseline：原版 Qwen3 continued pretraining
- PLE Full：Qwen3 + PLE，全量继续训练
- PLE Frozen：Qwen3 + PLE，只训练新增 PLE 参数

这些模板主要是为了统一记录实验配置，方便你后面把关键参数抄到命令行、PowerShell 脚本或更正式的实验管理工具里。

## Experiment Log Template

建议每次实验至少记录下面这些字段，避免后面回看时只剩 checkpoint 文件、不知道差异来自哪里。

```text
Experiment Name:
Date:
Base Checkpoint:
Tokenizer:
Train Data:
Eval Data:
PLE Dim:
Train New Params Only:
Max Length:
Batch Size:
Grad Accum:
Learning Rate:
Warmup Steps:
Gradient Checkpointing:
Train Steps / Epochs:

Final Train Loss:
Best Eval Loss:
Best Eval Perplexity:
Peak Memory:
Tokens / sec:

Notes:
- curve 是否稳定
- 是否出现过拟合
- 通用能力是否回退
- 和 baseline 相比的主观差异
```

## Suggested Experiment Plan

### Phase 1: 结构正确性

先回答“这条路径能不能稳地训练”：

- 前向是否跑通
- loss 是否正常下降
- PLE 参数是否参与反传
- padding / cache / checkpointing 是否安全

### Phase 2: 小规模 continued pretraining

建议至少做一组对照：

- Baseline: 原版 Qwen3
- Variant: Qwen3 + PLE

重点观察：

- 收敛速度
- 训练稳定性
- validation perplexity
- 相同 token budget 下的最终效果

### Phase 3: 下游任务评估

如果 continued pretraining 有正收益，再继续看：

- 指令跟随
- 领域问答
- 代码补全
- 长文本建模
- 结构化文本生成

不要只看训练 loss，最好同时评估通用能力是否明显回退。

## Research Framing

如果你希望把这个项目继续做成更像实验报告/论文原型的形式，可以把它理解为下面这组研究假设。

### Research Question

> 在 Qwen3 中引入 Gemma 4 风格的 per-layer embedding 后，是否能在有限继续训练预算下取得更好的领域适应性，而不显著损伤原始通用能力？

### Main Hypotheses

- H1：Qwen3 + PLE 在相同 token budget 下会比原版 Qwen3 收敛更快
- H2：Qwen3 + PLE 在领域验证集上的 perplexity 更低
- H3：Qwen3 + PLE 的收益主要体现在领域数据上，通用能力未必同步提升
- H4：如果训练策略不稳，PLE 可能放大过拟合和分布漂移问题

### Recommended Metrics

- 训练 loss
- validation perplexity
- 吞吐与显存开销
- 下游任务准确率 / win rate / pass rate
- 通用 benchmark 是否退化

### Minimum Ablations

至少建议做以下 ablation：

- Base Qwen3 vs Qwen3 + PLE
- 不同 `hidden_size_per_layer_input`
- 不同 continued pretraining 数据规模
- 是否只训新增参数 vs 全量训练
- continued pretraining 后是否再做 SFT

## Known Constraints

当前版本有几个明确边界：

- 这是实验仓库，不是生产就绪实现
- `modeling_qwen3.py` 文件头注明它源自自动生成流程；如果后续接入正式代码生成链路，需要把改动同步回对应 modular 源文件
- 当前优先支持标准文本训练路径，不默认承诺复杂推理入口全部可用
- 当前没有完整训练脚本、评测脚本和依赖锁文件

## Next Steps

如果你准备继续推进这个项目，建议按下面的优先级补齐：

1. 增加正式训练脚本和最小数据管线
2. 补 baseline vs PLE 的对照实验
3. 记录显存、速度、验证集曲线
4. 增加下游任务评测
5. 把 Qwen3 改动同步回真正的 modular 源文件，避免后续被覆盖

## Disclaimer

这个仓库当前更适合作为研究与结构实验原型，不代表该结构已经在大规模训练、长上下文、复杂生成路径和多入口推理场景下全部验证完成。
