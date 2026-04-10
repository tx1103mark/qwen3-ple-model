# Experiment Workflow

This file is an ASCII-safe quick guide for running baseline vs PLE experiments.

## 1. Prepare data and tokenizer

- Put training data in `data/train.jsonl` or `data/train.txt`
- Put validation data in `data/valid.jsonl` or `data/valid.txt`
- Ensure each JSONL line has a `text` field
- Have a local tokenizer path ready
- Have a local base Qwen3 checkpoint ready

## 2. Pick a template config

Available templates are under `experiments/configs/`:

- `baseline.example.json`
- `ple-full.example.json`
- `ple-frozen.example.json`

Copy one template to a working file and edit paths:

```powershell
Copy-Item experiments\configs\baseline.example.json experiments\configs\baseline.run.json
```

Update at least:

- `model_path`
- `tokenizer_path`
- `train_file`
- `eval_file`
- `output_dir`

## 3. Run an experiment from config

Dry run:

```powershell
python run_experiment.py --config experiments\configs\baseline.run.json --dry-run
```

Start training:

```powershell
python run_experiment.py --config experiments\configs\baseline.run.json
```

Override one or more fields without editing JSON:

```powershell
python run_experiment.py `
  --config experiments\configs\ple-full.example.json `
  --set output_dir=outputs\ple-full-r1 `
  --set hidden_size_per_layer_input=96
```

## 4. Resume and early stop

In config JSON, set:

- `resume_from`: previous output directory
- `early_stop_patience`: number of eval rounds without improvement before stopping

Or override from CLI:

```powershell
python run_experiment.py `
  --config experiments\configs\ple-full.example.json `
  --set resume_from=outputs\ple-full-r1 `
  --set early_stop_patience=3
```

## 5. Compare multiple runs

After runs complete, generate comparison tables:

```powershell
python compare_results.py `
  --inputs outputs\baseline outputs\ple-full outputs\ple-frozen `
  --output-csv outputs\comparison.csv `
  --output-md outputs\comparison.md
```

The script reads:

- `summary.json` for final status
- `metrics.jsonl` for latest train/eval metrics

## 6. Suggested minimal matrix

- Baseline: `hidden_size_per_layer_input=0`
- PLE Full: `hidden_size_per_layer_input=64`, full finetune
- PLE Frozen: `hidden_size_per_layer_input=64`, `train_new_params_only=true`

Keep data split, max length, and token budget identical across runs.
