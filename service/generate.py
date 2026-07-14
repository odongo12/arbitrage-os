"""Schema-constrained deterministic text generation (Custom_GPT_Enhancer_
Spec_v6.pdf section 3, Layer 2). No LLM is wired by default — output is
built directly against a fixed JSON shape from validated structured input,
so there is no sampling step to make non-deterministic in the first place.
Byte-identical repeats are guaranteed by the content-addressed cache in
cache.py (keyed on base_rev + adapter_rev), not by this function.

To wire a real HF text model instead of the local template path, set
ARBITRAGE_OS_MODEL_REPO / ARBITRAGE_OS_MODEL_REVISION (pin a commit SHA,
not a moving tag), add the greedy-decoding block from section 3 Layer 1,
and constrain output with `outlines` per Layer 2.
"""
from __future__ import annotations

SCHEMAS = {"arbitrage_dossier_summary", "gate_check_summary"}


def generate_arbitrage_dossier_summary(payload: dict) -> dict:
    named_user = payload.get("named_user", "unknown")
    value_gap = payload.get("value_gap", "unstated")
    arbitrage_type = payload.get("arbitrage_type", "information")
    inventory = payload.get("knowledge_inventory", [])
    return {
        "named_user": named_user,
        "value_gap": value_gap,
        "arbitrage_type": arbitrage_type,
        "n_inventory_items": len(inventory),
        "summary": (
            f"{named_user} gains a repeatable way to close the gap: {value_gap}. "
            f"Arbitrage type: {arbitrage_type}, backed by {len(inventory)} "
            "extracted knowledge item(s)."
        ),
    }


def generate_gate_check_summary(payload: dict) -> dict:
    gate1 = bool(payload.get("gate1_applicable", False))
    gate2 = bool(payload.get("gate2_named_user", False))
    refusal_count = int(payload.get("refusal_question_count", 0))
    gate3 = refusal_count >= 2
    all_passed = gate1 and gate2 and gate3
    blockers = []
    if not gate1:
        blockers.append("GATE 1: source has no applicable method/decision rules/thresholds")
    if not gate2:
        blockers.append("GATE 2: no specific daily user named")
    if not gate3:
        blockers.append(f"GATE 3: only {refusal_count}/2 refusal questions supplied")
    return {
        "gate1_passed": gate1,
        "gate2_passed": gate2,
        "gate3_passed": gate3,
        "all_passed": all_passed,
        "blockers": blockers,
        "recommendation": "proceed to package + hand off" if all_passed else "halt — do not ship",
    }


def generate(schema_name: str, payload: dict) -> dict:
    if schema_name == "arbitrage_dossier_summary":
        return generate_arbitrage_dossier_summary(payload)
    if schema_name == "gate_check_summary":
        return generate_gate_check_summary(payload)
    raise ValueError(f"unknown schema_name: {schema_name}")
