"""The Knowledge Arbitrage Run Protocol (Custom_GPT_Enhancer_Spec_v6.pdf
section 0.5) as callable, testable functions.

Steps 0-2 (Ingest/Triage/Extract) and Step 3 (Arbitrage) are judgement
calls only an LLM can make — reading the paper, deciding whether it's
applicable, naming the one real user. Those live in the skill's
instructions (see ~/.claude/skills/arbitrage-os/), not here. What belongs
in the service is the part that's actually checkable: Gate 3's refusal
requirement, and rendering the four Stage-3 artifacts into the markdown
shape the vault and the render_pdf.py knowledge renderer expect.
"""
from __future__ import annotations

import re
from typing import Any, Literal

ArbitrageType = Literal["information", "ai", "cross_domain", "technical"]


class ArbitrageError(Exception):
    pass


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "untitled"


def validate_eval_set(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """GATE 3 (section 0.5): 8 questions, >=2 tagged expected='refusal', each
    with the fields the eval gate (section 0 Stage 4 / section 7) needs."""
    if len(questions) < 8:
        raise ArbitrageError(f"GATE 3: expected 8 test questions, got {len(questions)}")
    for i, q in enumerate(questions):
        if "question" not in q or "expected" not in q:
            raise ArbitrageError(f"test question {i} missing 'question' or 'expected' field")
        if q["expected"] not in ("answer", "refusal"):
            raise ArbitrageError(f"test question {i}: expected must be 'answer' or 'refusal'")
    refusals = [q for q in questions if q["expected"] == "refusal"]
    if len(refusals) < 2:
        raise ArbitrageError(
            f"GATE 3 failed: only {len(refusals)}/2 required refusal questions supplied — "
            "do not ship until the out-of-scope list and grounding rule are tightened"
        )
    return {"gate3_passed": True, "total": len(questions), "refusal_count": len(refusals)}


def render_dossier(
    *, named_user: str, value_gap: str, arbitrage_type: ArbitrageType, knowledge_inventory: list[dict[str, str]]
) -> str:
    lines = [
        "# Arbitrage Dossier",
        "",
        f"**Named user:** {named_user}",
        f"**Value gap:** {value_gap}",
        f"**Arbitrage type:** {arbitrage_type}",
        "",
        "## Knowledge inventory",
    ]
    for item in knowledge_inventory:
        lines.append(f"- **{item.get('kind', 'item')}** ({item.get('source_section', 'n/a')}): {item['content']}")
    return "\n".join(lines) + "\n"


def render_gpt_config(*, name: str, description: str, instructions: str) -> str:
    return (
        f"# {name}\n\n"
        f"## Description\n{description}\n\n"
        f"## Instructions\n{instructions}\n"
    )


def render_distillate(
    *,
    title: str,
    headers: list[dict[str, str]],
    glossary: dict[str, str],
    worked_examples: list[str],
    out_of_scope: list[str],
) -> str:
    lines = [f"# {title} — Knowledge Distillate", ""]
    for section in headers:
        lines += [f"## {section['heading']}", section["content"], ""]
    if glossary:
        lines.append("## Glossary")
        lines += [f"- **{term}**: {defn}" for term, defn in glossary.items()]
        lines.append("")
    if worked_examples:
        lines.append("## Worked examples")
        lines += [f"{i+1}. {ex}" for i, ex in enumerate(worked_examples)]
        lines.append("")
    lines.append("## Out of scope / do not answer")
    lines += [f"- {item}" for item in out_of_scope] or ["- (none stated)"]
    return "\n".join(lines) + "\n"


def render_test_questions(questions: list[dict[str, Any]]) -> str:
    validate_eval_set(questions)
    lines = ["# Test Questions (8, >=2 refusal)", ""]
    for i, q in enumerate(questions, 1):
        lines.append(f"{i}. **[{q['expected']}]** {q['question']}")
    return "\n".join(lines) + "\n"
