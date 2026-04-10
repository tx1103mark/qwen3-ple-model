import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate experiment outputs into a comparison table.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more output directories that contain summary.json and optionally metrics.jsonl.",
    )
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/comparison.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("outputs/comparison.md"))
    return parser.parse_args()


def read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_last_metrics(path: Path):
    if not path.exists():
        return {"train_loss": None, "eval_loss": None, "eval_ppl": None}

    last_train = None
    last_eval = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("type") == "train":
                last_train = record
            elif record.get("type") == "eval":
                last_eval = record

    return {
        "train_loss": None if last_train is None else last_train.get("loss"),
        "eval_loss": None if last_eval is None else last_eval.get("loss"),
        "eval_ppl": None if last_eval is None else last_eval.get("perplexity"),
    }


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def build_rows(output_dirs):
    rows = []
    for item in output_dirs:
        output_dir = Path(item)
        summary = read_json(output_dir / "summary.json") or {}
        metrics = read_last_metrics(output_dir / "metrics.jsonl")

        row = {
            "run_dir": str(output_dir),
            "final_step": summary.get("final_step"),
            "best_eval_loss": summary.get("best_eval_loss"),
            "stop_reason": summary.get("stop_reason"),
            "train_new_params_only": summary.get("train_new_params_only"),
            "hidden_size_per_layer_input": summary.get("hidden_size_per_layer_input"),
            "last_train_loss": metrics["train_loss"],
            "last_eval_loss": metrics["eval_loss"],
            "last_eval_ppl": metrics["eval_ppl"],
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_dir",
        "final_step",
        "best_eval_loss",
        "stop_reason",
        "train_new_params_only",
        "hidden_size_per_layer_input",
        "last_train_loss",
        "last_eval_loss",
        "last_eval_ppl",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "run_dir",
        "final_step",
        "best_eval_loss",
        "stop_reason",
        "train_new_params_only",
        "hidden_size_per_layer_input",
        "last_train_loss",
        "last_eval_loss",
        "last_eval_ppl",
    ]
    header = "| " + " | ".join(columns) + " |"
    splitter = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, splitter]

    for row in rows:
        values = [fmt(row[column]) for column in columns]
        lines.append("| " + " | ".join(values) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    rows = build_rows(args.inputs)
    write_csv(args.output_csv, rows)
    write_markdown(args.output_md, rows)
    print(f"[done] wrote {args.output_csv}")
    print(f"[done] wrote {args.output_md}")


if __name__ == "__main__":
    main()
