# Data Placeholders

把实验数据放在这个目录下，推荐至少准备：

- `train.txt` 或 `train.jsonl`
- `valid.txt` 或 `valid.jsonl`

支持格式：

- `.txt`：每行一条文本
- `.jsonl`：每行一个 JSON，包含 `text` 字段

示例：

```json
{"text": "This is the first training sample."}
{"text": "This is the second training sample."}
```

注意：

- 当前 `train.py` 只做最小文本 continued pretraining，不负责复杂数据清洗
- 如果你做 baseline / PLE 对照，请确保所有实验使用相同的 train/eval 切分
