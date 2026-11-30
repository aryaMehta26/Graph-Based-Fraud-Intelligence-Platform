"""Fine-tune an investigator on the SFT v3 set with LoRA / QLoRA (#48, #49).

Provider-agnostic: the same file runs on Modal, Lightning, Kaggle, the GPU lab, or a Mac for a dry
run. Rows are the chat rows written by scripts/v3/build_sft.py (system, user, assistant), built with
the same prompt as inference (src/aml/v3/prompt.py).

Loss is on the assistant answer only. Each row is tokenized with the model's own chat template:
prompt = template(system, user, generation prompt), full = template(system, user, assistant); prompt
tokens get label -100. Rows longer than --max-seq are dropped (never truncated, so an answer is never
cut), and the count is reported. Models whose template rejects a system turn get the system text
merged into the user turn, the same way at training and inference.

    # dry run on a Mac (tiny model, a few steps, CPU/MPS, no quantization)
    python gpu/train_sft.py --model HuggingFaceTB/SmolLM2-135M-Instruct --train artifacts/v3/sft/sft_train.jsonl \
        --val artifacts/v3/sft/sft_val.jsonl --out /tmp/aml-dry --limit 16 --max-steps 4 --no-qlora
    # real run (CUDA, 4-bit QLoRA)
    python gpu/train_sft.py --model meta-llama/Llama-3.1-8B-Instruct --train .../sft_train.jsonl \
        --val .../sft_val.jsonl --out /vol/adapters/llama31-8b-v3 --epochs 2

Checkpoints: every --save-steps optimizer steps into --out/checkpoints (last 2 kept). Starting the
same command again resumes from the newest checkpoint, so a crash or timeout loses at most
--save-steps steps. On Modal the volume is committed in the background, so checkpoints survive.

Writes the LoRA adapter, the tokenizer and train_meta.json (model revision, data hashes, prompt
version, package versions, losses) to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from importlib import metadata
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def read_rows(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _ids(value) -> list[int]:
    """apply_chat_template(tokenize=True) returns a list, or a BatchEncoding in newer transformers."""
    if hasattr(value, "keys") and "input_ids" in value:
        value = value["input_ids"]
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def merge_system(messages: list[dict]) -> list[dict]:
    if not messages or messages[0]["role"] != "system":
        return messages
    system, rest = messages[0]["content"], messages[1:]
    first = dict(rest[0])
    first["content"] = system + "\n\n" + first["content"]
    return [first] + rest[1:]


def tokenize_row(tok, messages: list[dict], max_len: int, merge: bool) -> dict | None:
    msgs = merge_system(messages) if merge else messages
    prompt = msgs[:-1]
    p_ids = _ids(tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True))
    f_ids = _ids(tok.apply_chat_template(msgs, tokenize=True))
    if f_ids[: len(p_ids)] != p_ids:  # template renders the prompt differently once an answer follows
        answer = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
        f_ids = p_ids + answer + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    if len(f_ids) > max_len:
        return None
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


def needs_system_merge(tok) -> bool:
    try:
        tok.apply_chat_template([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], tokenize=False)
        return False
    except Exception:
        return True


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--no-qlora", action="store_true", help="full-precision base (Mac dry run, or large GPUs)")
    ap.add_argument("--limit", type=int, help="use only the first N rows of each file (dry runs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-steps", type=int, default=20, help="checkpoint every N optimizer steps (0: never)")
    ap.add_argument("--mlflow", default="", help="MLflow tracking URI (empty: no logging)")
    ap.add_argument("--push-to-hub", default="", help="private HF repo id for the adapter (empty: do not push)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    t0 = time.time()
    cuda = torch.cuda.is_available()
    qlora = cuda and not args.no_qlora
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    merge = needs_system_merge(tok)

    def load(path):
        kept, dropped, lengths = [], 0, []
        for row in read_rows(path, args.limit):
            feat = tokenize_row(tok, row["messages"], args.max_seq, merge)
            if feat is None:
                dropped += 1
                continue
            kept.append(feat)
            lengths.append(len(feat["input_ids"]))
        return kept, dropped, lengths

    train, dropped_train, lengths = load(args.train)
    val, dropped_val, _ = load(args.val) if args.val else ([], 0, [])
    answer_tokens = [sum(1 for x in f["labels"] if x != -100) for f in train]
    print(f"rows: train {len(train)} (+{dropped_train} dropped > {args.max_seq} tokens), val {len(val)} "
          f"(+{dropped_val}); tokens per row median {sorted(lengths)[len(lengths) // 2]} max {max(lengths)}; "
          f"answer tokens median {sorted(answer_tokens)[len(answer_tokens) // 2]}; system merged into user: {merge}",
          flush=True)

    model_kwargs = {"revision": args.revision}
    if qlora:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model_kwargs["torch_dtype"] = torch.bfloat16
    elif cuda:
        model_kwargs["torch_dtype"] = torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    except ValueError:  # image-text checkpoints (e.g. Gemma 4) without a causal-LM mapping
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False
    # Multimodal checkpoints: adapt the language model only. "all-linear" would also wrap the vision
    # tower, which we never use and which vLLM cannot load LoRA weights for.
    multimodal = getattr(model.config, "vision_config", None) is not None
    lora_targets = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
                    if multimodal else "all-linear")
    if qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                                             target_modules=lora_targets, task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"model {args.model}@{args.revision}: trainable {trainable:,} of {total:,} parameters; "
          f"{'QLoRA 4-bit' if qlora else 'LoRA'} on {'cuda' if cuda else 'cpu/mps'}", flush=True)

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    warmup = max(1, int(0.03 * total_steps))  # warmup_ratio was removed in transformers 5
    targs = TrainingArguments(
        output_dir=str(args.out / "checkpoints"), per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum, num_train_epochs=args.epochs,
        max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=warmup,
        logging_steps=1 if args.max_steps and 0 < args.max_steps <= 50 else 10,
        eval_strategy="epoch" if val and args.max_steps < 0 else ("steps" if val else "no"),
        eval_steps=args.max_steps if val and args.max_steps > 0 else None,
        save_strategy="steps" if args.save_steps > 0 else "no", save_steps=args.save_steps or 500,
        save_total_limit=2, bf16=cuda, gradient_checkpointing=not qlora, report_to=["mlflow"] if args.mlflow else [],
        seed=args.seed, remove_unused_columns=False, dataloader_num_workers=0,
    )
    if args.mlflow:
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow
        os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "aml-investigator-sft")
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val or None,
                      data_collator=Collator(tok.pad_token_id))
    ckpts = sorted((args.out / "checkpoints").glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[-1]))
    resume = str(ckpts[-1]) if ckpts else None
    if resume:
        print(f"resuming from {resume}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume)
    eval_metrics = trainer.evaluate() if val else {}

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    try:
        from huggingface_hub import HfApi
        revision_sha = HfApi().model_info(args.model, revision=args.revision).sha
    except Exception:
        revision_sha = None
    first_row = read_rows(args.train, 1)[0]
    meta = {
        "base_model": args.model, "revision": args.revision, "revision_sha": revision_sha,
        "prompt_version": first_row.get("prompt_version"), "method": "QLoRA 4-bit nf4" if qlora else "LoRA",
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout, "target_modules": "all-linear"},
        "train": {"file": str(args.train), "sha256": sha256(args.train), "rows": len(train), "dropped": dropped_train,
                  "limit": args.limit},
        "val": {"file": str(args.val), "sha256": sha256(args.val), "rows": len(val), "dropped": dropped_val} if args.val else None,
        "max_seq": args.max_seq, "epochs": args.epochs, "max_steps": args.max_steps, "lr": args.lr,
        "effective_batch": args.batch * args.grad_accum, "seed": args.seed, "system_merged_into_user": merge,
        "train_loss": result.training_loss, "global_steps": result.global_step,
        "eval_loss": eval_metrics.get("eval_loss"),
        "eval_perplexity": math.exp(eval_metrics["eval_loss"]) if eval_metrics.get("eval_loss") is not None else None,
        "log_history": trainer.state.log_history, "seconds": round(time.time() - t0, 1), "resumed_from": resume, "lora_targets": lora_targets,
        "model_class": type(model.get_base_model()).__name__, "versions": versions(),
        "hardware": torch.cuda.get_device_name(0) if cuda else platform.machine(),
    }
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"done in {meta['seconds']}s: train loss {meta['train_loss']:.4f}, eval loss {meta['eval_loss']}, "
          f"adapter -> {args.out}", flush=True)
    if args.push_to_hub:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push_to_hub, private=True, exist_ok=True)
        commit = api.upload_folder(folder_path=str(args.out), repo_id=args.push_to_hub,
                                   ignore_patterns=["checkpoints/*"], commit_message=f"adapter from {args.model}")
        print(f"pushed to {args.push_to_hub} ({commit.oid if hasattr(commit, 'oid') else commit})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
