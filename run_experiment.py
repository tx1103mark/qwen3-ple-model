import argparse
import json
import shlex
import subprocess
from pathlib import Path


BOOLEAN_FLAGS = {
    "gradient_checkpointing": "--gradient-checkpointing",
    "shuffle": "--shuffle",
    "bf16": "--bf16",
    "train_new_params_only": "--train-new-params-only",
}

KEY_TO_ARG = {
    "train_file": "--train-file",
    "eval_file": "--eval-file",
    "tokenizer_path": "--tokenizer-path",
    "model_path": "--model-path",
    "config_path": "--config-path",
    "output_dir": "--output-dir",
    "max_length": "--max-length",
    "batch_size": "--batch-size",
    "eval_batch_size": "--eval-batch-size",
    "gradient_accumulation_steps": "--gradient-accumulation-steps",
    "learning_rate": "--learning-rate",
    "weight_decay": "--weight-decay",
    "num_epochs": "--num-epochs",
    "max_train_steps": "--max-train-steps",
    "warmup_steps": "--warmup-steps",
    "log_every": "--log-every",
    "save_every": "--save-every",
    "eval_every": "--eval-every",
    "seed": "--seed",
    "hidden_size_per_layer_input": "--hidden-size-per-layer-input",
    "vocab_size_per_layer_input": "--vocab-size-per-layer-input",
    "max_grad_norm": "--max-grad-norm",
    "resume_from": "--resume-from",
    "early_stop_patience": "--early-stop-patience",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run train.py from an experiment JSON config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to an experiment JSON file.")
    parser.add_argument("--python-bin", type=str, default="python", help="Python executable used to run train.py.")
    parser.add_argument("--dry-run", action="store_true", help="Only print the command.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config keys, for example --set learning_rate=1e-5 --set max_train_steps=100",
    )
    return parser.parse_args()


def parse_override(item: str):
    if "=" not in item:
        raise ValueError(f"Invalid override format: {item}. Expected KEY=VALUE.")
    key, value = item.split("=", 1)
    key = key.strip()
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return key, value.lower() == "true"
    try:
        if "." in value:
            return key, float(value)
        return key, int(value)
    except ValueError:
        return key, value


def load_config(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_required(config: dict):
    required = ["train_file", "tokenizer_path", "output_dir"]
    missing = [key for key in required if key not in config or str(config[key]).strip() == ""]
    if missing:
        raise ValueError(f"Missing required keys in experiment config: {missing}")
    if "model_path" not in config and "config_path" not in config:
        raise ValueError("Provide either `model_path` or `config_path` in experiment config.")


def build_command(python_bin: str, config: dict):
    command = [python_bin, "train.py"]

    for key, arg_name in KEY_TO_ARG.items():
        if key not in config:
            continue
        value = config[key]
        if value is None or value == "":
            continue
        command.extend([arg_name, str(value)])

    for key, flag in BOOLEAN_FLAGS.items():
        if config.get(key):
            command.append(flag)

    return command


def main():
    args = parse_args()
    config = load_config(args.config)

    for item in args.set:
        key, value = parse_override(item)
        config[key] = value

    validate_required(config)
    command = build_command(args.python_bin, config)

    if "name" in config:
        print(f"[experiment] {config['name']}")
    if "description" in config:
        print(f"[description] {config['description']}")

    quoted = " ".join(shlex.quote(part) for part in command)
    print(f"[cmd] {quoted}")

    if args.dry_run:
        return

    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
