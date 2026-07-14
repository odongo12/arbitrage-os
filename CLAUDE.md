# arbitrage-os

Implementation of `Custom_GPT_Enhancer_Spec_v6.pdf` (Arbitrage-to-Adaptive
Edition, with Run Protocol). Read that spec's section numbers referenced
throughout this codebase's docstrings for full context; this file is the
map of how the pieces fit together.

## Architecture (spec section 2)

```
Claude Code skill (~/.claude/skills/arbitrage-os/)
    |  Run Protocol steps 0-5: reads a paper, writes files directly.
    |  No service call needed for this half.
    v
ArbitrageVault\ (git-backed, opens in Obsidian)
    raw/            immutable ingested sources, hashed + provenance
    wiki/           compiled pages: status draft->reviewed->stable,
                     confidence, contradiction flags
    gpts/<slug>/     per-paper deliverable bundle (dossier, gpt-config,
                     distillate, test-questions)
    _training/       growing LoRA seed corpus (corpus.jsonl)
    _eval/           growing eval gate (eval_gate.jsonl, 6+2 per source)
    _meta/           bounded accumulated heuristics
    ^
    |  Step 6 hand-off, only if service/main.py is reachable at localhost
    |
service/ (FastAPI) -- deterministic authority + registry tier
    cache.py     content-addressed cache, keyed on (base_rev, adapter_rev)
    vault.py     Vault class: same raw/wiki/gpts layout as above
    adapters.py  AdapterRegistry: flat JSON array, promote/rollback gated
    arbitrage.py Gate 3 validation + markdown renderers for the 4 artifacts
    router.py    keyword-override task router
    generate.py  schema-constrained template generation (no LLM wired)
    main.py      mounts every endpoint from spec section 4's table
    ^
    |  never in the request path
    |
training/ -- offline PEFT/LoRA loop (spec section 3.5)
    train_adapter.py   corpus.jsonl -> candidate adapter, corpus-hash-tagged
    eval_gate.py        candidate -> refusal hard-gate + task score -> registry
```

## The key design decision

The spec's Run Protocol (section 0.5) reads like it produces one Custom
GPT per paper. It also says (same section, "Handling a multi-source run")
that every additional source re-enters the same wiki, corpus, and eval
gate. This repo resolves that by treating **the vault as the one thing
that accumulates** — every paper still gets its own `gpts/<slug>/` bundle,
but `wiki/`, `_training/corpus.jsonl`, and `_eval/eval_gate.jsonl` are
shared and grow stricter with every source, exactly as section 0.5
describes.

## What actually needs the service running vs. not

- Steps 0-5 of the Run Protocol (ingest through validate) are pure LLM
  authoring — Claude reads the paper and writes markdown files into the
  vault directly. **The service does not need to be running for this.**
- The service matters for: (a) serving a *finished*, deployed Custom GPT
  deterministically (its whole reason to exist per section 1 — "the GPT
  becomes a thin router... the service is the only place where
  determinism, the wiki, and adaptation are enforced"), and (b) giving the
  skill an optional, non-blocking hand-off point at Step 6 for registry
  bookkeeping (`/wiki/compile`, `/wiki/export`, `/adapters`).

## Reused patterns (with attribution, no vendored code)

Patterns below were read from `C:\Users\HP\RNAiCropDesignerGPT` (a v3-spec
predecessor) and `C:\Users\HP\scientific-video-os` for structure only —
all code in this repo is newly written, not copied:

- `service/auth.py`, `service/cache.py` atomic-write pattern, and the
  git-backed vault auto-commit pattern: same shape as
  `RNAiCropDesignerGPT/service/{auth,cache,vault}.py`.
- `gpt/export_openapi.py`, `knowledge/render_pdf.py`: same generator
  shape as `RNAiCropDesignerGPT/gpt/export_openapi.py` and
  `knowledge/render_pdf.py`.
- `service/adapters.py`'s flat `registry.json` array: same shape as
  `scientific-video-os/registry.json`.

The v4-v6 LoRA/adapter/wiki-compile layer (`service/vault.py`'s raw/wiki
split, `service/adapters.py`, `training/`) has **no prior-project
precedent** — it stayed docs-only in every earlier build and is genuinely
new here.

## Local dev

```bash
cd service && pip install -r requirements.txt
cp .env.example .env  # edit ARBITRAGE_OS_API_KEY
uvicorn service.main:app --reload --app-dir ..
```

## Deferred (not done in this build pass)

- Pushing this repo to GitHub.
- Standing up a live HuggingFace Space or Render deployment.
- Actually running `training/train_adapter.py` (needs GPU + base model).
