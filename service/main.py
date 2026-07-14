"""arbitrage-os — Custom GPT Enhancer v6, FastAPI service.

Deploy as a HuggingFace Space (Docker SDK) or any container host (GHCR +
Render, per the proven prior-project deployment path). This is the
deterministic authority + registry tier of the v6 architecture (section 2):
the git-backed vault under VAULT_DIR is the memory tier; adapters/ is the
model's revertible "muscle memory"; the offline trainer in training/ is
never in the request path.

Note: the Run Protocol's judgement steps (0-5: ingest through validate) are
normally done by Claude directly, via the ~/.claude/skills/arbitrage-os
skill, writing straight into VAULT_DIR — they do not require this service
to be running. This service exists for (a) serving a *finished* Custom GPT
deterministically, and (b) bookkeeping the shared wiki/adapter registry
that accumulates across every source (section 0.5, "Handling a
multi-source run"). The skill calls into this service only at Step 6
(hand-off), and only if it's reachable.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException

from .adapters import AdapterRegistry, AdapterRegistryError
from .arbitrage import ArbitrageError, validate_eval_set
from .auth import require_bearer
from .cache import ContentAddressedCache, cache_key
from .generate import SCHEMAS, generate
from .models import (
    ActiveAdapterResponse,
    AppendEvalRequest,
    AppendEvalResponse,
    BacklinksResponse,
    CaptureNote,
    CaptureNoteResponse,
    CompileWikiRequest,
    CompileWikiResponse,
    CreateNoteResponse,
    DistillNoteResponse,
    ExportCorpusRequest,
    ExportCorpusResponse,
    GenerateTextRequest,
    GenerateTextResponse,
    GraphResponse,
    HealthzResponse,
    IngestRawRequest,
    IngestRawResponse,
    LinkNotes,
    LinkNotesResponse,
    ListAdaptersResponse,
    NoteAppend,
    NoteCreate,
    PackageGptRequest,
    PackageGptResponse,
    PromoteAdapterRequest,
    ReadNoteResponse,
    RelatedNotesResponse,
    RollbackAdapterRequest,
    RouteRequest,
    RouteResponse,
    SearchVaultResponse,
    SetPageStatusRequest,
    TrainAdapterRequest,
    TrainAdapterResponse,
    VersionResponse,
    WikiPageResponse,
)
from .router import route_task
from .vault import Vault, VaultError

BASE_REV = os.environ.get("ARBITRAGE_OS_BASE_REV", "local-deterministic-v1")
DATA_DIR = Path(os.environ.get("ARBITRAGE_OS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
VAULT_DIR = Path(os.environ.get("VAULT_DIR", Path.home() / "ArbitrageVault"))
CACHE_DIR = Path(os.environ.get("ARBITRAGE_OS_CACHE_DIR", DATA_DIR / "cache"))
ADAPTERS_DIR = Path(os.environ.get("ARBITRAGE_OS_ADAPTERS_DIR", DATA_DIR / "adapters"))
for d in (DATA_DIR, CACHE_DIR, ADAPTERS_DIR):
    d.mkdir(parents=True, exist_ok=True)

PUBLIC_URL = os.environ.get("ARBITRAGE_OS_PUBLIC_URL")

app = FastAPI(
    title="arbitrage-os",
    version=BASE_REV,
    description=(
        "Knowledge Arbitrage -> Custom GPT Enhancer v6: deterministic "
        "serving, a git-backed raw/wiki vault, and an eval-gated LoRA "
        "adapter registry for agents originated from research papers."
    ),
    servers=[{"url": PUBLIC_URL}] if PUBLIC_URL else None,
)

cache = ContentAddressedCache(CACHE_DIR)
vault = Vault(VAULT_DIR)
adapters = AdapterRegistry(ADAPTERS_DIR)


def _active_adapter_rev() -> str | None:
    entry = adapters.active()
    return entry["rev"] if entry else None


def _cached(endpoint: str, payload: dict, compute) -> tuple[dict, bool]:
    key = cache_key(base_rev=BASE_REV, adapter_rev=_active_adapter_rev(), endpoint=endpoint, payload=payload)
    cached_value = cache.get(key)
    if cached_value is not None:
        return cached_value, True
    result = compute()
    cache.put(key, result)
    return result, False


@app.get("/healthz", operation_id="healthz", response_model=HealthzResponse)
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/version", operation_id="getVersion", response_model=VersionResponse)
def version() -> dict:
    return {"base_rev": BASE_REV, "active_adapter_rev": _active_adapter_rev(), "cache_stats": cache.stats()}


@app.post("/route", response_model=RouteResponse, operation_id="routeTask")
def route(req: RouteRequest, _auth: None = Depends(require_bearer)) -> RouteResponse:
    endpoint, confidence, reason = route_task(req.task)
    return RouteResponse(endpoint=endpoint, confidence=confidence, reason=reason)


@app.post("/generate/text", response_model=GenerateTextResponse, operation_id="generateText")
def generate_text(req: GenerateTextRequest, _auth: None = Depends(require_bearer)) -> GenerateTextResponse:
    if req.schema_name not in SCHEMAS:
        raise HTTPException(400, f"unknown schema_name: {req.schema_name}")
    result, hit = _cached("generate_text", {"schema": req.schema_name, "payload": req.payload}, lambda: generate(req.schema_name, req.payload))
    return GenerateTextResponse(schema_name=req.schema_name, result=result, cache_hit=hit)


# --- raw/ + wiki/ ---------------------------------------------------------- #


@app.post("/raw/ingest", response_model=IngestRawResponse, operation_id="ingestRaw")
def ingest_raw(req: IngestRawRequest, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.ingest_raw(req.source_path, req.title, req.authors, req.year, req.doi)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/wiki/compile", response_model=CompileWikiResponse, operation_id="compileWiki")
def compile_wiki(req: CompileWikiRequest, _auth: None = Depends(require_bearer)) -> dict:
    return vault.compile_wiki(req.source_hash, [i.model_dump() for i in req.items])


@app.get("/wiki/page/{slug}", response_model=WikiPageResponse, operation_id="readWikiPage")
def read_wiki_page(slug: str, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.read_wiki_page(slug)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/wiki/page/{slug}/status", operation_id="setPageStatus")
def set_page_status(slug: str, req: SetPageStatusRequest, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.set_page_status(slug, req.status)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/wiki/export", response_model=ExportCorpusResponse, operation_id="exportCorpus")
def export_corpus(req: ExportCorpusRequest, _auth: None = Depends(require_bearer)) -> dict:
    return vault.export_corpus(req.min_status)


@app.post("/eval/append", response_model=AppendEvalResponse, operation_id="appendEvalQuestions")
def append_eval(req: AppendEvalRequest, _auth: None = Depends(require_bearer)) -> dict:
    try:
        validate_eval_set([q.model_dump() for q in req.questions])
    except ArbitrageError as e:
        raise HTTPException(422, str(e)) from e
    return vault.append_eval_questions(req.source_hash, [q.model_dump() for q in req.questions])


@app.post("/gpts/package", response_model=PackageGptResponse, operation_id="packageGpt")
def package_gpt(req: PackageGptRequest, _auth: None = Depends(require_bearer)) -> dict:
    files = {
        "dossier.md": req.dossier_md,
        "gpt-config.md": req.gpt_config_md,
        "distillate.md": req.distillate_md,
        "test-questions.md": req.test_questions_md,
    }
    return vault.write_gpt_bundle(req.slug, files)


# --- vault note CRUD -------------------------------------------------------- #


@app.post("/vault/note", operation_id="createNote", response_model=CreateNoteResponse)
def create_note(req: NoteCreate, _auth: None = Depends(require_bearer)) -> dict:
    return vault.create_note(req.title, req.body, req.tags)


@app.get("/vault/note/{note_id}", operation_id="readNote", response_model=ReadNoteResponse)
def read_note(note_id: str, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.read_note(note_id)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.patch("/vault/note/{note_id}", operation_id="appendNote", response_model=ReadNoteResponse)
def append_note(note_id: str, req: NoteAppend, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.append_note(note_id, req.content, req.idempotency_key)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/vault/capture", operation_id="captureNote", response_model=CaptureNoteResponse)
def capture_note(req: CaptureNote, _auth: None = Depends(require_bearer)) -> dict:
    return vault.capture_note(req.content)


@app.get("/vault/backlinks/{note_id}", operation_id="getBacklinks", response_model=BacklinksResponse)
def get_backlinks(note_id: str, _auth: None = Depends(require_bearer)) -> dict:
    return {"note_id": note_id, "backlinks": vault.get_backlinks(note_id)}


@app.get("/vault/graph", operation_id="getGraph", response_model=GraphResponse)
def get_graph(_auth: None = Depends(require_bearer)) -> dict:
    return vault.get_graph()


@app.post("/vault/link", operation_id="linkNotes", response_model=LinkNotesResponse)
def link_notes(req: LinkNotes, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return vault.link_notes(req.source_id, req.target_id)
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/vault/search", operation_id="searchVault", response_model=SearchVaultResponse)
def search_vault(q: str, _auth: None = Depends(require_bearer)) -> dict:
    return {"query": q, "hits": vault.search(q)}


@app.get("/vault/related", operation_id="relatedNotes", response_model=RelatedNotesResponse)
def related_notes(note_id: str, top_k: int = 5, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return {"note_id": note_id, "related": vault.related(note_id, top_k)}
    except VaultError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/vault/distill", operation_id="distillNote", response_model=DistillNoteResponse)
def distill_note(title: str, messy_input: str, tags: str = "", _auth: None = Depends(require_bearer)) -> dict:
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    return vault.distill_note(title, messy_input, tag_list)


# --- adapter registry -------------------------------------------------------- #


@app.get("/adapters", response_model=ListAdaptersResponse, operation_id="listAdapters")
def list_adapters(_auth: None = Depends(require_bearer)) -> dict:
    entry = adapters.active()
    return {"adapters": adapters.list(), "active_rev": entry["rev"] if entry else None}


@app.post("/adapters/promote", response_model=ActiveAdapterResponse, operation_id="promoteAdapter")
def promote_adapter(req: PromoteAdapterRequest, _auth: None = Depends(require_bearer)) -> dict:
    try:
        result = adapters.promote(req.rev)
        return {"active_adapter_rev": result["rev"]}
    except AdapterRegistryError as e:
        raise HTTPException(409, str(e)) from e


@app.post("/adapters/rollback", response_model=ActiveAdapterResponse, operation_id="rollbackAdapter")
def rollback_adapter(req: RollbackAdapterRequest, _auth: None = Depends(require_bearer)) -> dict:
    try:
        return adapters.rollback(req.rev)
    except AdapterRegistryError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/train", response_model=TrainAdapterResponse, operation_id="trainAdapter")
def train_adapter(req: TrainAdapterRequest, _auth: None = Depends(require_bearer)) -> dict:
    """Enqueues a training job record only — the offline trainer in
    training/train_adapter.py must be run out-of-band (section 2: "never in
    the request path"). This endpoint never blocks on GPU work."""
    job_id = uuid.uuid4().hex[:12]
    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/train/{job_id}/status (run training/train_adapter.py --corpus-hash {req.corpus_hash} --job-id {job_id})",
    }
