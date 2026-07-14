"""Deterministic task router (Custom_GPT_Enhancer_Spec_v6.pdf section 4:
"keep the keyword switch as a fast override table"). Scores keyword overlap
per endpoint bucket; ties are broken lexicographically so the decision is
reproducible and cacheable under the same content-addressed key.

Upgrade path (not wired by default, to avoid a heavy embedding-model
dependency in the base image): replace `_KEYWORDS` scoring with cosine
similarity against pinned sentence-embedding prototype vectors per
endpoint — see section 4's "Router improvement" note. The router can also
select which adapter serves a request (e.g. by detected domain); that hook
is left for the caller (main.py) since it needs the adapter registry.
"""
from __future__ import annotations

_KEYWORDS: dict[str, tuple[str, ...]] = {
    "raw_ingest": ("upload", "ingest", "new paper", "attach pdf", "source document"),
    "compile_wiki": ("compile", "extract", "decision rule", "threshold", "wiki page"),
    "package_gpt": ("package", "custom gpt", "name description instructions", "distillate"),
    "eval_gate": ("test question", "refusal", "validate", "eval gate", "not covered"),
    "adapters": ("adapter", "lora", "promote", "rollback", "train", "fine-tune"),
    "vault": ("note", "vault", "remember", "save this", "backlink", "search my notes", "distill"),
    "generate_text": ("report", "summary", "dossier", "write up"),
}


def route_task(task: str) -> tuple[str, float, str]:
    task_lower = task.lower()
    scores: dict[str, int] = {}
    for endpoint, keywords in _KEYWORDS.items():
        scores[endpoint] = sum(1 for kw in keywords if kw in task_lower)

    best_endpoint = max(sorted(scores.keys()), key=lambda e: scores[e])
    best_score = scores[best_endpoint]
    if best_score == 0:
        return "generate_text", 0.2, "no keyword match; defaulting to generate_text"

    total_keywords = len(_KEYWORDS[best_endpoint])
    confidence = round(min(1.0, best_score / max(1, total_keywords)), 3)
    matched = [kw for kw in _KEYWORDS[best_endpoint] if kw in task_lower]
    return best_endpoint, confidence, f"matched keywords: {', '.join(matched)}"
