import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable, List, Optional

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from configuration_qwen3 import Qwen3Config
from modeling_qwen3 import Qwen3ForCausalLM


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minimal continued pretraining script for Qwen3 with per-layer embedding enabled."
    )
    parser.add_argument("--train-file", type=Path, required=True, help="Path to a .txt or .jsonl training file.")
    parser.add_argument("--eval-file", type=Path, default=None, help="Optional .txt or .jsonl validation file.")
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        required=True,
        help="Local tokenizer directory or model id understood by AutoTokenizer.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional local checkpoint directory. If omitted, a model is built from --config-path.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("qwen3-0.6b/config.json"),
        help="Config JSON used when --model-path is not provided.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-train-steps", type=int, default=0, help="Optional hard cap on optimizer steps.")
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=0, help="Run validation every N optimizer steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size-per-layer-input", type=int, default=64)
    parser.add_argument(
        "--vocab-size-per-layer-input",
        type=int,
        default=None,
        help="Defaults to tokenizer vocab size when omitted.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing. `use_cache` will stay disabled during training.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Run the forward pass under bfloat16 autocast when CUDA bf16 is available.",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle examples every epoch. Recommended for continued pretraining.",
    )
    parser.add_argument(
        "--train-new-params-only",
        action="store_true",
        help="Freeze the original Qwen3 backbone and only train newly introduced PLE parameters.",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping norm. Set to 0 to disable clipping.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Path to a previous run output directory containing trainer_state.json and optimizer.pt.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Stop training after this many evals without improvement. Disabled when set to 0.",
    )
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_text_rows(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    if path.suffix == ".txt":
        rows = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif path.suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if "text" not in record:
                raise ValueError("JSONL rows must contain a `text` field.")
            text = str(record["text"]).strip()
            if text:
                rows.append(text)
    else:
        raise ValueError("Only .txt and .jsonl training files are supported.")

    if not rows:
        raise ValueError("No training text was loaded from the provided file.")
    return rows


class PackedTextDataset(Dataset):
    def __init__(self, texts: Iterable[str], tokenizer, max_length: int):
        eos_text = tokenizer.eos_token or "\n"
        joined_text = eos_text.join(texts)
        token_ids = tokenizer(joined_text, add_special_tokens=False)["input_ids"]

        if tokenizer.eos_token_id is not None:
            token_ids.append(tokenizer.eos_token_id)

        self.examples = []
        for start in range(0, len(token_ids) - 1, max_length):
            chunk = token_ids[start : start + max_length]
            if len(chunk) < 2:
                continue
            self.examples.append(torch.tensor(chunk, dtype=torch.long))

        if not self.examples:
            raise ValueError("Tokenization produced no usable training chunks. Try a smaller --max-length.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


def collate_batch(batch: List[torch.Tensor], pad_token_id: int):
    max_len = max(item.size(0) for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for row, item in enumerate(batch):
        length = item.size(0)
        input_ids[row, :length] = item
        attention_mask[row, :length] = 1

    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def load_config(config_path: Path) -> Qwen3Config:
    config_dict = json.loads(config_path.read_text(encoding="utf-8"))
    return Qwen3Config(**config_dict)


def load_model(args, tokenizer):
    if args.model_path:
        config = Qwen3Config.from_pretrained(args.model_path)
    else:
        config = load_config(args.config_path)

    config.hidden_size_per_layer_input = args.hidden_size_per_layer_input
    config.vocab_size_per_layer_input = args.vocab_size_per_layer_input or tokenizer.vocab_size
    config.pad_token_id = tokenizer.pad_token_id

    model = Qwen3ForCausalLM(config)

    if args.model_path:
        pretrained_model = Qwen3ForCausalLM.from_pretrained(args.model_path)
        missing, unexpected = model.load_state_dict(pretrained_model.state_dict(), strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys when loading checkpoint: {unexpected}")
        if missing:
            print(f"[warn] Missing keys when enabling PLE from checkpoint: {len(missing)} new parameters initialized.")

    return model


def maybe_freeze_backbone(model: Qwen3ForCausalLM):
    trainable_prefixes = (
        "model.embed_tokens_per_layer",
        "model.per_layer_model_projection",
        "model.per_layer_projection_norm",
    )
    trainable_suffixes = (
        ".per_layer_input_gate.weight",
        ".per_layer_projection.weight",
        ".post_per_layer_input_norm.weight",
    )

    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        should_train = name.startswith(trainable_prefixes) or name.endswith(trainable_suffixes)
        if should_train:
            trainable_params += param.numel()
            param.requires_grad_(True)
        else:
            param.requires_grad_(False)

    print(f"[info] trainable parameters after freezing: {trainable_params}/{total_params}")


def build_scheduler(optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_dataloader(dataset, batch_size: int, tokenizer, shuffle: bool):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )


def evaluate(model, dataloader, device, use_bf16: bool):
    model.eval()
    losses = []
    autocast_dtype = torch.bfloat16 if use_bf16 else None

    with torch.no_grad():
        for batch in dataloader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_bf16):
                outputs = model(**batch, use_cache=False)
            losses.append(outputs.loss.detach().float().item())

    model.train()

    if not losses:
        return None

    mean_loss = sum(losses) / len(losses)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss) if mean_loss < 20 else float("inf"),
    }


def write_metrics(path: Path, record: dict):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(output_dir: Path, tag: str, model, tokenizer, record: Optional[dict] = None):
    save_dir = output_dir / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    if record is not None:
        (save_dir / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return save_dir


def save_training_state(
    output_dir: Path,
    optimizer,
    scheduler,
    optimizer_step_count: int,
    best_eval_loss: Optional[float],
    no_improve_count: int,
):
    torch.save(optimizer.state_dict(), output_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), output_dir / "scheduler.pt")
    state = {
        "optimizer_step_count": optimizer_step_count,
        "best_eval_loss": best_eval_loss,
        "no_improve_count": no_improve_count,
    }
    (output_dir / "trainer_state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def maybe_resume(output_dir: Path, optimizer, scheduler):
    state_path = output_dir / "trainer_state.json"
    optimizer_path = output_dir / "optimizer.pt"
    scheduler_path = output_dir / "scheduler.pt"

    if not state_path.exists():
        raise FileNotFoundError(f"Resume state not found: {state_path}")
    if not optimizer_path.exists():
        raise FileNotFoundError(f"Resume optimizer state not found: {optimizer_path}")
    if not scheduler_path.exists():
        raise FileNotFoundError(f"Resume scheduler state not found: {scheduler_path}")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu"))
    return state


def write_summary(output_dir: Path, summary: dict):
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_texts = read_text_rows(args.train_file)
    train_dataset = PackedTextDataset(train_texts, tokenizer=tokenizer, max_length=args.max_length)
    train_dataloader = make_dataloader(train_dataset, args.batch_size, tokenizer, args.shuffle)

    eval_dataloader = None
    if args.eval_file is not None:
        eval_texts = read_text_rows(args.eval_file)
        eval_dataset = PackedTextDataset(eval_texts, tokenizer=tokenizer, max_length=args.max_length)
        eval_dataloader = make_dataloader(eval_dataset, args.eval_batch_size, tokenizer, False)
    else:
        eval_dataset = None

    model = load_model(args, tokenizer)
    if args.train_new_params_only:
        maybe_freeze_backbone(model)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    model.to(device)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    total_steps = max(1, steps_per_epoch * args.num_epochs)
    if args.max_train_steps > 0:
        total_steps = min(total_steps, args.max_train_steps)
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_steps=args.warmup_steps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.jsonl"
    running_loss = 0.0
    optimizer_step_count = 0
    accumulation_count = 0
    optimizer.zero_grad(set_to_none=True)
    best_eval_loss = None
    no_improve_count = 0
    resumed_from = None

    if args.resume_from is not None:
        resumed_from = str(args.resume_from)
        resume_state = maybe_resume(args.resume_from, optimizer, scheduler)
        optimizer_step_count = int(resume_state.get("optimizer_step_count", 0))
        best_eval_loss = resume_state.get("best_eval_loss")
        no_improve_count = int(resume_state.get("no_improve_count", 0))
        print(f"[resume] step={optimizer_step_count} best_eval_loss={best_eval_loss}")

    print(f"[info] device={device} bf16={use_bf16} train_examples={len(train_dataset)}")
    if eval_dataset is not None:
        print(f"[info] eval_examples={len(eval_dataset)}")
    print(
        f"[info] ple_dim={model.config.hidden_size_per_layer_input} "
        f"vocab_per_layer={model.config.vocab_size_per_layer_input} total_steps={total_steps}"
    )

    stop_training = False
    stop_reason = "completed"
    for epoch in range(args.num_epochs):
        for batch_index, batch in enumerate(train_dataloader, start=1):
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            autocast_dtype = torch.bfloat16 if use_bf16 else None

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_bf16):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss / args.gradient_accumulation_steps

            loss.backward()
            running_loss += loss.item()
            accumulation_count += 1

            should_step = accumulation_count == args.gradient_accumulation_steps or batch_index == len(train_dataloader)
            if not should_step:
                continue

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step_count += 1
            accumulation_count = 0

            if optimizer_step_count % args.log_every == 0:
                avg_loss = running_loss / args.log_every
                record = {
                    "type": "train",
                    "epoch": epoch + 1,
                    "step": optimizer_step_count,
                    "lr": scheduler.get_last_lr()[0],
                    "loss": avg_loss,
                }
                write_metrics(metrics_path, record)
                print(
                    f"[train] epoch={epoch + 1} step={optimizer_step_count}/{total_steps} "
                    f"lr={record['lr']:.6e} loss={record['loss']:.4f}"
                )
                running_loss = 0.0

            if args.save_every > 0 and optimizer_step_count % args.save_every == 0:
                save_dir = save_checkpoint(args.output_dir, f"checkpoint-{optimizer_step_count}", model, tokenizer)
                save_training_state(args.output_dir, optimizer, scheduler, optimizer_step_count, best_eval_loss, no_improve_count)
                print(f"[save] checkpoint written to {save_dir}")

            if eval_dataloader is not None and args.eval_every > 0 and optimizer_step_count % args.eval_every == 0:
                eval_record = evaluate(model, eval_dataloader, device, use_bf16)
                eval_record.update({"type": "eval", "epoch": epoch + 1, "step": optimizer_step_count})
                write_metrics(metrics_path, eval_record)
                print(
                    f"[eval] epoch={epoch + 1} step={optimizer_step_count} "
                    f"loss={eval_record['loss']:.4f} ppl={eval_record['perplexity']:.4f}"
                )

                if best_eval_loss is None or eval_record["loss"] < best_eval_loss:
                    best_eval_loss = eval_record["loss"]
                    no_improve_count = 0
                    best_dir = save_checkpoint(args.output_dir, "best", model, tokenizer, eval_record)
                    print(f"[best] new best checkpoint written to {best_dir}")
                else:
                    no_improve_count += 1

                save_training_state(args.output_dir, optimizer, scheduler, optimizer_step_count, best_eval_loss, no_improve_count)

                if args.early_stop_patience > 0 and no_improve_count >= args.early_stop_patience:
                    stop_training = True
                    stop_reason = "early_stop"
                    print(f"[stop] early stopping triggered after {no_improve_count} evals without improvement")
                    break

            if args.max_train_steps > 0 and optimizer_step_count >= args.max_train_steps:
                stop_training = True
                stop_reason = "max_train_steps"
                break

        if stop_training:
            break

    if eval_dataloader is not None:
        final_eval_record = evaluate(model, eval_dataloader, device, use_bf16)
        final_eval_record.update({"type": "eval", "epoch": epoch + 1, "step": optimizer_step_count, "tag": "final"})
        write_metrics(metrics_path, final_eval_record)
        print(
            f"[eval-final] step={optimizer_step_count} "
            f"loss={final_eval_record['loss']:.4f} ppl={final_eval_record['perplexity']:.4f}"
        )

        if best_eval_loss is None or final_eval_record["loss"] < best_eval_loss:
            save_checkpoint(args.output_dir, "best", model, tokenizer, final_eval_record)

    final_record = {"tag": "final", "step": optimizer_step_count}
    final_dir = save_checkpoint(args.output_dir, "final", model, tokenizer, final_record)
    save_training_state(args.output_dir, optimizer, scheduler, optimizer_step_count, best_eval_loss, no_improve_count)
    summary = {
        "resumed_from": resumed_from,
        "final_step": optimizer_step_count,
        "best_eval_loss": best_eval_loss,
        "early_stop_patience": args.early_stop_patience,
        "stop_reason": stop_reason,
        "train_new_params_only": args.train_new_params_only,
        "hidden_size_per_layer_input": args.hidden_size_per_layer_input,
        "output_dir": str(args.output_dir),
    }
    write_summary(args.output_dir, summary)
    print(f"[done] final checkpoint written to {final_dir}")


if __name__ == "__main__":
    main()
