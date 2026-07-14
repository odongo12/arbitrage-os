"""Pydantic request/response schemas for the arbitrage-os service."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ArbitrageType = Literal["information", "ai", "cross_domain", "technical"]
PageStatus = Literal["draft", "reviewed", "stable"]
ExpectedAnswer = Literal["answer", "refusal"]


class HealthzResponse(BaseModel):
    status: str


class CacheStats(BaseModel):
    hits: int
    misses: int
    entries: int


class VersionResponse(BaseModel):
    base_rev: str
    active_adapter_rev: Optional[str]
    cache_stats: CacheStats


class RouteRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=4000)


class RouteResponse(BaseModel):
    endpoint: str
    confidence: float
    reason: str


class GenerateTextRequest(BaseModel):
    schema_name: Literal["arbitrage_dossier_summary", "gate_check_summary"]
    payload: dict


class GenerateTextResponse(BaseModel):
    schema_name: str
    result: dict
    cache_hit: bool


# --- raw/ + wiki/ (Run Protocol steps 0, 2, 6) --------------------------- #


class IngestRawRequest(BaseModel):
    source_path: str = Field(..., min_length=1)
    title: str = ""
    authors: str = ""
    year: str = ""
    doi: str = ""


class IngestRawResponse(BaseModel):
    hash: str
    raw_path: str


class KnowledgeItem(BaseModel):
    page_title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    kind: Literal["finding", "decision_rule", "table", "limitation", "glossary"] = "finding"
    confidence: float = Field(0.8, ge=0.0, le=1.0)


class CompileWikiRequest(BaseModel):
    source_hash: str
    items: list[KnowledgeItem]


class CompileWikiResponse(BaseModel):
    changed_pages: list[str]
    new_pages: list[str]
    contradictions: list[str]


class WikiPageResponse(BaseModel):
    id: str
    frontmatter: dict
    markdown: str


class SetPageStatusRequest(BaseModel):
    status: PageStatus


class ExportCorpusRequest(BaseModel):
    min_status: PageStatus = "reviewed"


class ExportCorpusResponse(BaseModel):
    corpus_hash: str
    row_count: int
    path: str


class EvalQuestion(BaseModel):
    question: str = Field(..., min_length=1)
    expected: ExpectedAnswer


class AppendEvalRequest(BaseModel):
    source_hash: str
    questions: list[EvalQuestion] = Field(..., min_length=8, max_length=8)


class AppendEvalResponse(BaseModel):
    appended: int
    refusal_questions: int
    path: str


class PackageGptRequest(BaseModel):
    slug: str = Field(..., min_length=1, max_length=100)
    dossier_md: str
    gpt_config_md: str
    distillate_md: str
    test_questions_md: str


class PackageGptResponse(BaseModel):
    slug: str
    path: str
    files: list[str]


# --- vault note CRUD ------------------------------------------------------ #


class NoteCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    body: str = ""
    tags: list[str] = []


class NoteAppend(BaseModel):
    content: str
    idempotency_key: str = Field(..., min_length=1, max_length=200)


class CaptureNote(BaseModel):
    content: str = Field(..., min_length=1)


class LinkNotes(BaseModel):
    source_id: str
    target_id: str


class CreateNoteResponse(BaseModel):
    id: str
    path: str


class ReadNoteResponse(BaseModel):
    id: str
    markdown: str


class CaptureNoteResponse(BaseModel):
    capture_id: str


class BacklinksResponse(BaseModel):
    note_id: str
    backlinks: list[str]


class GraphEdge(BaseModel):
    source: str
    target: str


class GraphResponse(BaseModel):
    nodes: list[str]
    edges: list[GraphEdge]


class LinkNotesResponse(BaseModel):
    source_id: str
    target_id: str
    linked: bool


class SearchHit(BaseModel):
    id: str
    snippet: str


class SearchVaultResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class RelatedNote(BaseModel):
    id: str
    overlap_score: int


class RelatedNotesResponse(BaseModel):
    note_id: str
    related: list[RelatedNote]


class DistillNoteResponse(BaseModel):
    note_id: str
    status: str


# --- adapter registry (section 3.5 / 4 / 7) ------------------------------ #


class AdapterEntry(BaseModel):
    rev: str
    status: Literal["candidate", "active", "retired"]
    corpus_hash: str
    eval_score: dict
    refusal_gate_passed: bool
    created_at: str
    promoted_at: Optional[str]


class ListAdaptersResponse(BaseModel):
    adapters: list[AdapterEntry]
    active_rev: Optional[str]


class PromoteAdapterRequest(BaseModel):
    rev: str


class RollbackAdapterRequest(BaseModel):
    rev: Optional[str] = None


class ActiveAdapterResponse(BaseModel):
    active_adapter_rev: Optional[str]


class TrainAdapterRequest(BaseModel):
    corpus_hash: str
    notes: str = ""


class TrainAdapterResponse(BaseModel):
    job_id: str
    status: str
    status_url: str
