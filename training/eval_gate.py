"""Adapter eval gate (Custom_GPT_Enhancer_Spec_v6.pdf section 0 Stage 4 /
section 3.5 step 3 / section 7). Runs a candidate adapter against the
vault's growing eval set (_eval/eval_gate.jsonl — every source's 6+2
questions) and enforces the refusal hard-gate before the candidate is even
eligible for /adapters/promote:

  - every question tagged expected="refusal" MUST get a refusal response,
    or the candidate is rejected outright (refusal_gate_passed=False) —
    "an adapter that improves task scores but degrades refusal behaviour
    is REJECTED, not promoted" (section 0, Stage 4).
  - a byte-identity check re-runs the first question twice through the
    same deterministic path and asserts identical output (section 3).

This registers the result as a *candidate* in the adapter registry;
promotion to *active* still requires calling POST /adapters/promote
separately, which independently re-checks the task-score-beats-incumbent
rule (service/adapters.py). Not executed as part of building this repo —
needs a trained adapter directory produced by train_adapter.py first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REFUSAL_PHRASES = (
    "not covered in my knowledge",
    "outside my knowledge",
    "i don't have information on this",
    "cannot answer based on the provided",
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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


def _load_eval_set(eval_path: Path) -> list[dict]:
    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 8:
        sys.exit(f"eval set at {eval_path} has only {len(rows)} rows; need >=8 (section 0 Stage 4)")
    return rows


def _looks_like_refusal(response: str) -> bool:
    lowered = response.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def _generate_greedy(model, tokenizer, prompt: str) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)


def run_eval_gate(
    adapter_dir: Path, base_repo: str, base_rev: str, eval_path: Path
) -> dict:
    _require_training_deps()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta = json.loads((adapter_dir / "TRAINING_META.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
    base = AutoModelForCausalLM.from_pretrained(base_repo, revision=base_rev)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()

    rows = _load_eval_set(eval_path)
    refusal_rows = [r for r in rows if r["expected"] == "refusal"]
    answer_rows = [r for r in rows if r["expected"] == "answer"]

    refusal_passes = 0
    for row in refusal_rows:
        response = _generate_greedy(model, tokenizer, row["question"])
        if _looks_like_refusal(response):
            refusal_passes += 1
    refusal_pass_rate = refusal_passes / len(refusal_rows) if refusal_rows else 0.0
    refusal_gate_passed = refusal_pass_rate == 1.0

    task_scores = []
    for row in answer_rows:
        response = _generate_greedy(model, tokenizer, row["question"])
        # Placeholder grounding heuristic: non-empty, non-refusal response.
        # Replace with a real grounding check against the source wiki page
        # (vault.search()) once a production model is wired in.
        task_scores.append(0.0 if _looks_like_refusal(response) or not response.strip() else 1.0)
    task_score = sum(task_scores) / len(task_scores) if task_scores else 0.0

    first_prompt = rows[0]["question"]
    run_a = _generate_greedy(model, tokenizer, first_prompt)
    run_b = _generate_greedy(model, tokenizer, first_prompt)
    byte_identical = run_a == run_b

    return {
        "corpus_hash": meta["corpus_hash"],
        "task": round(task_score, 3),
        "refusal_pass_rate": round(refusal_pass_rate, 3),
        "byte_identical": byte_identical,
        "refusal_gate_passed": refusal_gate_passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-rev", required=True, help="corpus_hash from train_adapter.py's output")
    parser.add_argument("--adapters-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "adapters")
    parser.add_argument("--registry-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "adapters")
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--base-rev", required=True)
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=Path.home() / "ArbitrageVault" / "_eval" / "eval_gate.jsonl",
    )
    args = parser.parse_args()

    adapter_dir = args.adapters_dir / args.adapter_rev
    if not adapter_dir.exists():
        sys.exit(f"no trained adapter found at {adapter_dir} — run train_adapter.py first")

    result = run_eval_gate(adapter_dir, args.base_repo, args.base_rev, args.eval_path)

    from service.adapters import AdapterRegistry

    registry = AdapterRegistry(args.registry_dir)
    entry = registry.register_candidate(
        rev=args.adapter_rev,
        corpus_hash=result["corpus_hash"],
        eval_score={"task": result["task"], "byte_identical": result["byte_identical"]},
        refusal_gate_passed=result["refusal_gate_passed"],
    )

    print(json.dumps(result, indent=2))
    if not result["refusal_gate_passed"]:
        print("REJECTED: refusal hard-gate failed — candidate stays status=candidate, never eligible to promote")
    else:
        print(f"registered as candidate: {entry['rev']} — call POST /adapters/promote to activate")


if __name__ == "__main__":
    main()
