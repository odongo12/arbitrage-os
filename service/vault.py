"""Git-backed Obsidian-compatible vault with the v6 raw/ -> wiki/ compile
lifecycle (Custom_GPT_Enhancer_Spec_v6.pdf sections 0.5 and 5).

Two tiers, matching the spec's "immutable source, compounding output":
  raw/   ingested sources, hashed, never edited after ingest.
  wiki/  compiled, atomic, cross-linked pages with a status/confidence
         lifecycle (draft -> reviewed -> stable) and contradiction flags.

Plus the general-purpose note surface (inbox/, backlinks, search, related,
distill) carried over from the v3 vault precedent, now scoped to wiki/ so
"a wiki page" and "a vault note" are the same object.

Every mutation is atomic (temp file + rename, never truncate in place) and
committed to git, giving free history/diff/rollback per section 7's
recursion guardrails.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from .cache import atomic_write_json

WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n\n?(.*)$", re.DOTALL)
PageStatus = Literal["draft", "reviewed", "stable"]
_seen_idempotency_keys: set[str] = set()


class VaultError(Exception):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slugify(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or f"page-{uuid.uuid4().hex[:8]}"


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    fm: dict[str, Any] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            items = [v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()]
            fm[key] = items
        else:
            fm[key] = value.strip("'\"")
    return fm, m.group(2)


def _render_frontmatter(fm: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in fm.items():
        if isinstance(value, list):
            lines.append(f"{key}: [{', '.join(value)}]")
        else:
            lines.append(f"{key}: {value}")
    lines.append("---\n")
    return "\n".join(lines)


class Vault:
    def __init__(self, vault_dir: str | Path):
        self.dir = Path(vault_dir)
        for sub in ("raw", "wiki", "gpts", "inbox", "_meta", "_training", "_eval"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._ensure_git_repo()

    # ------------------------------------------------------------------ #
    # git plumbing (same non-destructive pattern throughout this service)
    # ------------------------------------------------------------------ #
    def _run_git(self, *args: str) -> str:
        result = subprocess.run(["git", *args], cwd=self.dir, capture_output=True, text=True)
        return result.stdout.strip()

    def _ensure_git_repo(self) -> None:
        if not (self.dir / ".git").exists():
            subprocess.run(["git", "init"], cwd=self.dir, capture_output=True, text=True)
            subprocess.run(["git", "config", "user.email", "vault@arbitrage-os.local"], cwd=self.dir)
            subprocess.run(["git", "config", "user.name", "Arbitrage OS Vault"], cwd=self.dir)

    def _commit(self, message: str) -> None:
        subprocess.run(["git", "add", "-A"], cwd=self.dir, capture_output=True, text=True)
        subprocess.run(
            ["git", "commit", "-m", message, "--allow-empty-message", "-q"],
            cwd=self.dir,
            capture_output=True,
            text=True,
        )

    def _atomic_write(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
        tmp.replace(path)

    # ------------------------------------------------------------------ #
    # raw/ — Step 0 (Ingest) of the Run Protocol
    # ------------------------------------------------------------------ #
    def ingest_raw(self, source_path: str | Path, title: str, authors: str, year: str, doi: str) -> dict:
        source_path = Path(source_path)
        if not source_path.exists():
            raise VaultError(f"source file not found: {source_path}")
        content = source_path.read_bytes()
        content_hash = hashlib.sha256(content).hexdigest()[:16]
        dest = self.dir / "raw" / f"{content_hash}{source_path.suffix or '.pdf'}"
        if not dest.exists():
            dest.write_bytes(content)
        provenance = {
            "hash": content_hash,
            "original_filename": source_path.name,
            "title": title,
            "authors": authors,
            "year": year,
            "doi": doi,
            "ingested_at": _now(),
        }
        atomic_write_json(self.dir / "raw" / f"{content_hash}.provenance.json", provenance)
        self._commit(f"raw: ingest {content_hash} ({title or source_path.name})")
        return {"hash": content_hash, "raw_path": str(dest)}

    # ------------------------------------------------------------------ #
    # wiki/ — compileWiki, page lifecycle, contradiction flagging
    # ------------------------------------------------------------------ #
    def _wiki_path(self, slug: str) -> Path:
        return self.dir / "wiki" / f"{slug}.md"

    def compile_wiki(self, source_hash: str, items: list[dict[str, Any]]) -> dict:
        """items: [{"page_title", "content", "kind", "confidence"}, ...] — the
        knowledge inventory from Run Protocol Step 2 (Extract)."""
        changed, created, contradictions = [], [], []
        for item in items:
            slug = _slugify(item["page_title"])
            path = self._wiki_path(slug)
            source_link = f"[[raw/{source_hash}]]"
            if path.exists():
                fm, body = _split_frontmatter(path.read_text(encoding="utf-8"))
                sources = fm.get("sources", [])
                if isinstance(sources, str):
                    sources = [sources]
                is_new_source = source_link not in sources
                overlap = _word_overlap(body, item["content"])
                if is_new_source and overlap < 0.35 and overlap > 0.02:
                    body += (
                        f"\n\n## Contradiction flagged ({source_link}, {_now()})\n"
                        f"New source disagrees with the existing page content below "
                        f"instead of silently overwriting it:\n\n{item['content']}\n"
                    )
                    contradictions.append(slug)
                    fm["status"] = "draft"
                else:
                    body += f"\n\n## From {source_link}\n{item['content']}\n"
                    fm["status"] = "draft" if is_new_source else fm.get("status", "draft")
                if is_new_source:
                    sources.append(source_link)
                fm["sources"] = sources
                fm["confidence"] = round(
                    min(float(fm.get("confidence", 1.0)), float(item.get("confidence", 0.8))), 3
                )
                fm["updated"] = _now()
                self._atomic_write(path, _render_frontmatter(fm) + body)
                changed.append(slug)
            else:
                fm = {
                    "id": slug,
                    "title": item["page_title"],
                    "status": "draft",
                    "confidence": round(float(item.get("confidence", 0.8)), 3),
                    "kind": item.get("kind", "finding"),
                    "sources": [source_link],
                    "created": _now(),
                    "updated": _now(),
                }
                body = f"# {item['page_title']}\n\n## From {source_link}\n{item['content']}\n"
                self._atomic_write(path, _render_frontmatter(fm) + body)
                created.append(slug)
        self._commit(f"wiki: compile {len(items)} item(s) from raw/{source_hash}")
        return {"changed_pages": changed, "new_pages": created, "contradictions": contradictions}

    def read_wiki_page(self, slug: str) -> dict:
        path = self._wiki_path(slug)
        if not path.exists():
            raise VaultError(f"wiki page not found: {slug}")
        fm, body = _split_frontmatter(path.read_text(encoding="utf-8"))
        return {"id": slug, "frontmatter": fm, "markdown": body}

    def set_page_status(self, slug: str, status: PageStatus) -> dict:
        path = self._wiki_path(slug)
        if not path.exists():
            raise VaultError(f"wiki page not found: {slug}")
        fm, body = _split_frontmatter(path.read_text(encoding="utf-8"))
        fm["status"] = status
        fm["updated"] = _now()
        self._atomic_write(path, _render_frontmatter(fm) + body)
        self._commit(f"wiki: {slug} -> {status}")
        return {"id": slug, "status": status}

    def export_corpus(self, min_status: PageStatus = "reviewed") -> dict:
        """exportCorpus (section 5 / 3.5): stable, reviewed pages -> training
        JSONL. Draft pages are excluded so an unreviewed claim never silently
        becomes training signal (section 8, "Training-data hygiene")."""
        import json

        rank = {"draft": 0, "reviewed": 1, "stable": 2}
        rows: list[dict] = []
        for path in sorted((self.dir / "wiki").glob("*.md")):
            fm, body = _split_frontmatter(path.read_text(encoding="utf-8"))
            if rank.get(fm.get("status", "draft"), 0) < rank[min_status]:
                continue
            rows.append(
                {
                    "instruction": f"Summarize what is known about: {fm.get('title', path.stem)}",
                    "response": body.strip(),
                    "source_page": fm.get("id", path.stem),
                    "sources": fm.get("sources", []),
                }
            )
        corpus_path = self.dir / "_training" / "corpus.jsonl"
        content = "\n".join(json.dumps(r, sort_keys=True) for r in rows)
        self._atomic_write(corpus_path, content + ("\n" if content else ""))
        corpus_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        self._commit(f"training: export corpus ({len(rows)} rows, {corpus_hash})")
        return {"corpus_hash": corpus_hash, "row_count": len(rows), "path": str(corpus_path)}

    def append_eval_questions(self, source_hash: str, questions: list[dict]) -> dict:
        """Appends a source's 6+2 test questions (Run Protocol Step 5) to the
        shared, growing eval gate (section 0, Stage 4 / section 7)."""
        import json

        eval_path = self.dir / "_eval" / "eval_gate.jsonl"
        existing = eval_path.read_text(encoding="utf-8") if eval_path.exists() else ""
        rows = [
            {**q, "source": source_hash, "added_at": _now()} for q in questions
        ]
        new_content = existing + "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n"
        self._atomic_write(eval_path, new_content)
        self._commit(f"eval: append {len(rows)} question(s) from raw/{source_hash}")
        n_refusal = sum(1 for q in questions if q.get("expected") == "refusal")
        return {"appended": len(rows), "refusal_questions": n_refusal, "path": str(eval_path)}

    # ------------------------------------------------------------------ #
    # gpts/<slug>/ — Step 4 (Package) deliverable bundle
    # ------------------------------------------------------------------ #
    def write_gpt_bundle(self, slug: str, files: dict[str, str]) -> dict:
        """files: {"dossier.md": ..., "gpt-config.md": ..., "distillate.md": ...,
        "test-questions.md": ...} — section 0.5 "What the user gets back"."""
        bundle_dir = self.dir / "gpts" / slug
        for filename, content in files.items():
            self._atomic_write(bundle_dir / filename, content)
        self._commit(f"gpts: package bundle for {slug}")
        return {"slug": slug, "path": str(bundle_dir), "files": sorted(files.keys())}

    # ------------------------------------------------------------------ #
    # general note surface (inbox/, backlinks, graph, search, related) —
    # operates over wiki/ + inbox/ so a "note" and a "wiki page" coincide
    # ------------------------------------------------------------------ #
    def create_note(self, title: str, body: str, tags: list[str]) -> dict:
        note_id = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
        fm = {"id": note_id, "title": title, "tags": tags, "created": _now()}
        self._atomic_write(self._wiki_path(note_id), _render_frontmatter(fm) + "\n" + body + "\n")
        self._commit(f"vault: create note {note_id}")
        return {"id": note_id, "path": str(self._wiki_path(note_id))}

    def read_note(self, note_id: str) -> dict:
        path = self._wiki_path(note_id)
        if not path.exists():
            raise VaultError(f"note not found: {note_id}")
        return {"id": note_id, "markdown": path.read_text(encoding="utf-8")}

    def append_note(self, note_id: str, content: str, idempotency_key: str) -> dict:
        dedupe_key = f"{note_id}:{idempotency_key}"
        if dedupe_key in _seen_idempotency_keys:
            return self.read_note(note_id)
        path = self._wiki_path(note_id)
        if not path.exists():
            raise VaultError(f"note not found: {note_id}")
        existing = path.read_text(encoding="utf-8")
        self._atomic_write(path, existing.rstrip("\n") + "\n\n" + content + "\n")
        self._commit(f"vault: append to {note_id}")
        _seen_idempotency_keys.add(dedupe_key)
        return self.read_note(note_id)

    def capture_note(self, content: str) -> dict:
        daily_id = time.strftime("daily-%Y-%m-%d", time.gmtime())
        path = self.dir / "inbox" / f"{daily_id}.md"
        if not path.exists():
            self._atomic_write(path, f"---\nid: {daily_id}\ntags: [daily]\n---\n\n- {content}\n")
        else:
            existing = path.read_text(encoding="utf-8")
            self._atomic_write(path, existing.rstrip("\n") + f"\n- {content}\n")
        self._commit(f"vault: capture into {daily_id}")
        return {"capture_id": daily_id}

    def link_notes(self, source_id: str, target_id: str) -> dict:
        for a, b in ((source_id, target_id), (target_id, source_id)):
            path = self._wiki_path(a)
            if not path.exists():
                raise VaultError(f"note not found: {a}")
            body = path.read_text(encoding="utf-8")
            if f"[[{b}]]" not in body:
                self._atomic_write(path, body.rstrip("\n") + f"\n\n[[{b}]]\n")
        self._commit(f"vault: link {source_id} <-> {target_id}")
        return {"source_id": source_id, "target_id": target_id, "linked": True}

    def _all_notes(self) -> list[Path]:
        return sorted((self.dir / "wiki").glob("*.md"))

    def get_backlinks(self, note_id: str) -> list[str]:
        linking = []
        for path in self._all_notes():
            if path.stem == note_id:
                continue
            body = path.read_text(encoding="utf-8")
            if note_id in [w.split("/")[-1] for w in WIKILINK_RE.findall(body)]:
                linking.append(path.stem)
        return linking

    def get_graph(self) -> dict:
        nodes = [p.stem for p in self._all_notes()]
        edges = []
        for path in self._all_notes():
            body = path.read_text(encoding="utf-8")
            for target in WIKILINK_RE.findall(body):
                edges.append({"source": path.stem, "target": target.split("/")[-1]})
        return {"nodes": nodes, "edges": edges}

    def search(self, query: str) -> list[dict]:
        query_lower = query.lower()
        hits = []
        for path in self._all_notes():
            body = path.read_text(encoding="utf-8")
            if query_lower in body.lower():
                hits.append({"id": path.stem, "snippet": _snippet(body, query_lower)})
        return hits

    def related(self, note_id: str, top_k: int = 5) -> list[dict]:
        """Keyword-overlap fallback (no embedding model wired by default)."""
        target_path = self._wiki_path(note_id)
        if not target_path.exists():
            raise VaultError(f"note not found: {note_id}")
        target_words = _words(target_path.read_text(encoding="utf-8"))
        scored = []
        for path in self._all_notes():
            if path.stem == note_id:
                continue
            words = _words(path.read_text(encoding="utf-8"))
            overlap = len(target_words & words)
            if overlap:
                scored.append({"id": path.stem, "overlap_score": overlap})
        scored.sort(key=lambda r: (-r["overlap_score"], r["id"]))
        return scored[:top_k]

    def distill_note(self, title: str, messy_input: str, tags: list[str]) -> dict:
        existing = self.search(title)
        if existing:
            return {"note_id": existing[0]["id"], "status": "existing_match_found"}
        lines = [ln.strip() for ln in messy_input.splitlines() if ln.strip()]
        body = "\n".join(f"- {ln}" for ln in lines)
        created = self.create_note(title=title, body=body, tags=tags)
        return {"note_id": created["id"], "status": "created"}


def _snippet(body: str, query_lower: str, width: int = 80) -> str:
    idx = body.lower().find(query_lower)
    start = max(0, idx - width // 2)
    return body[start : start + width].replace("\n", " ")


def _words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", text)}


def _word_overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 1.0
    return len(wa & wb) / len(wa | wb)
