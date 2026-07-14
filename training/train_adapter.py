"""Offline LoRA adapter training (Custom_GPT_Enhancer_Spec_v6.pdf section
3.5). Never runs in the request path — invoke this manually or from a CI/
scheduled job after /wiki/export has produced a new corpus.jsonl.

Usage:
    pip install -r training/requirements-training.txt
    python training/train_adapter.py \
        --corpus-path C:\\Users\\HP\\ArbitrageVault\\_training\\corpus.jsonl \
        --base-repo <hf-repo> --base-rev <pinned-commit-sha> \
        --output-dir C:\\Users\\HP\\arbitrage-os\\data\\adapters

This script has not been executed as part of building this repo — it needs
a GPU and a real base-model repo/commit SHA the operator supplies. Running
it without `torch`/`peft`/`transformers` installed fails fast with a clear
message instead of a confusing traceback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path


def _require_training_deps() -> None:
    missing = [m for m in ("torch", "transformers", "peft") if _cannot_import(m)]
    if missing:
        sys.exit(
            "Missing training dependencies: "
            + ", ".join(missing)
            + ". Run: pip install -r training/requirements-training.txt"
        )


def _cannot_import(module: str) -> bool:
    try:
        __import__(module)
        return False
    except ImportError:
        return True


def _load_corpus(corpus_path: Path) -> list[dict]:
    rows = []
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        sys.exit(f"corpus at {corpus_path} is empty — run /wiki/export first")
    return rows


def _corpus_hash(rows: list[dict]) -> str:
    canon = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _set_determinism(seed: int) -> None:
    """Section 3, Layer 1 — same determinism knobs used at serve time, so a
    training run is at least internally reproducible run-to-run."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def train(
    corpus_path: Path,
    base_repo: str,
    base_rev: str,
    output_dir: Path,
    seed: int = 0,
    r: int = 16,
    lora_alpha: int = 32,
) -> str:
    """Returns the adapter revision (== corpus hash, per the spec's
    corpus-hash-tagged candidate convention in section 3.5 step 2)."""
    _require_training_deps()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from datasets import Dataset

    rows = _load_corpus(corpus_path)
    corpus_hash = _corpus_hash(rows)
    _set_determinism(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
    base = AutoModelForCausalLM.from_pretrained(base_repo, revision=base_rev)  # frozen + pinned

    cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)  # base stays frozen; only A,B train

    def _to_text(row: dict) -> dict:
        return {"text": f"### Instruction:\n{row['instruction']}\n\n### Response:\n{row['response']}"}

    dataset = Dataset.from_list([_to_text(r) for r in rows])

    def _tokenize(batch: dict) -> dict:
        return tokenizer(batch["text"], truncation=True, max_length=1024)

    tokenized = dataset.map(_tokenize, batched=True, remove_columns=["text"])

    adapter_dir = output_dir / corpus_hash
    args = TrainingArguments(
        output_dir=str(adapter_dir / "checkpoints"),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        learning_rate=1e-4,
        seed=seed,
        data_seed=seed,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=tokenized)
    trainer.train()

    model.save_pretrained(str(adapter_dir))  # few-MB adapter, hashed by corpus content
    (adapter_dir / "TRAINING_META.json").write_text(
        json.dumps(
            {
                "corpus_hash": corpus_hash,
                "base_repo": base_repo,
                "base_rev": base_rev,
                "seed": seed,
                "r": r,
                "lora_alpha": lora_alpha,
                "n_rows": len(rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return corpus_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-path", required=True, type=Path)
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--base-rev", required=True, help="pinned commit SHA, not a moving tag")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rev = train(args.corpus_path, args.base_repo, args.base_rev, args.output_dir, args.seed)
    print(f"trained candidate adapter_rev={rev} -> {args.output_dir / rev}")
    print("next: python training/eval_gate.py --adapter-rev " + rev)


if __name__ == "__main__":
    main()
