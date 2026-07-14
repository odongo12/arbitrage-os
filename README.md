# arbitrage-os

A working implementation of the **Custom GPT Enhancer v6** spec
("Arbitrage-to-Adaptive Edition, with Run Protocol"): a persistent system
that turns published research papers into deterministic, memory-backed,
eval-gated Custom GPTs — one source in, one adapting agent out.

## What this is

- **A FastAPI service** (`service/`) — the deterministic serving + registry
  authority. Content-addressed cache (byte-identical repeats), a
  git-backed vault with a `raw/` -> `wiki/` compile lifecycle, and an
  eval-gated LoRA adapter registry.
- **A companion Obsidian vault** at `%USERPROFILE%\ArbitrageVault` — the
  memory tier. Opens directly in Obsidian desktop; every mutation is a git
  commit, so rollback is `git revert`, not "hope for the best."
- **A Claude Code skill** at `~/.claude/skills/arbitrage-os/` — the actual
  trigger. Whenever a research paper is uploaded in a Claude Code session,
  the skill runs the spec's 7-step Run Protocol directly (no service call
  required for steps 0-5) and writes every deliverable into the vault.
- **Offline LoRA training** (`training/`) — real PEFT/LoRA code per the
  spec's section 3.5 sketch. Not run as part of building this repo; needs
  a GPU and a base-model repo/commit SHA you supply.

## Why "one persistent system" instead of one repo per paper

Section 0.5 of the spec describes a **multi-source run**: each new paper
re-enters the Run Protocol, compiles into the *same* wiki (flagging
contradictions instead of overwriting), contributes to the *same* LoRA
seed corpus, and adds its own 6+2 questions to the *same* eval gate. So
this repo and its vault are built to accumulate across every paper you
ever run through it — each paper still gets its own deliverable bundle
under `ArbitrageVault/gpts/<slug>/`, but the wiki/corpus/eval-gate
infrastructure is shared and grows stricter over time.

## Quickstart (local, no cloud deployment)

```bash
cd service
pip install -r requirements.txt
cp .env.example .env   # then edit ARBITRAGE_OS_API_KEY to a real secret
uvicorn service.main:app --reload --app-dir ..
```

Then:

```bash
curl http://127.0.0.1:8000/healthz
python gpt/export_openapi.py   # regenerate gpt/openapi.json from the running app
```

## Deployment

Two Dockerfiles are provided, kept deliberately separate:

- `service/Dockerfile` — HuggingFace Space shape (port 7860, `/data` volume).
- `service/Dockerfile.ghcr` — GHCR + Render shape (`$PORT` env var), matching
  the deployment path actually used by the prior RNAiCropDesignerGPT build.

`.github/workflows/build-and-push.yml` builds and pushes the GHCR image on
every push to `service/**`. No live Space or Render service has been stood
up as part of building this repo — that's a separate step you trigger with
your own HuggingFace/Render account.

## Adapter training

```bash
pip install -r training/requirements-training.txt
python training/train_adapter.py --corpus-path <vault>/_training/corpus.jsonl \
    --base-repo <hf-repo> --base-rev <pinned-sha> --output-dir data/adapters
python training/eval_gate.py --adapter-rev <corpus_hash> \
    --base-repo <hf-repo> --base-rev <pinned-sha>
```

`eval_gate.py` enforces the refusal hard-gate before a candidate is even
eligible for `POST /adapters/promote`; promotion additionally requires
beating the incumbent's task score (`service/adapters.py`).

## Layout

See `CLAUDE.md` for the full architecture writeup and how the Claude Code
skill drives this repo.
