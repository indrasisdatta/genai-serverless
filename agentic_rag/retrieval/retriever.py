"""Retriever - vector + keyword (hybrid) search returning parent documents.
  - Parent-child chunks in pgvector; parents fetched after ranking
  - Hybrid: vector + Postgres full-text, fused with RRF
  - is_current filter (supersede-don't-delete)
"""

from dataclasses import dataclass
from typing import Optional, TypedDict

from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from langchain_core.embeddings import Embeddings


class Source(TypedDict):
    ref: str  # first 8 chars of parent_id, used in citations
    parent_id: str
    doc_id: str | None
    slug: str | None
    title: str | None
    section: str | None
    content: str


class ChildHit(TypedDict):
    id: str
    parent_id: str
    content: str


_PARENTS_SQL = text("""
    SELECT p.id, p.doc_id, p.section_path, p.content, d.slug, d.title
    FROM parent_documents p
    LEFT JOIN documents d ON d.doc_id = p.doc_id      -- LEFT: /upload rows have no doc_id
    WHERE p.id = ANY(CAST(:ids AS uuid[]))
""")


@dataclass
class Retriever:
    session_factory: sessionmaker
    embeddings: Embeddings

    def _where(self, product_line: str | None, params: dict) -> str:
        clauses = ["c.is_current"]
        if product_line:
            # Adjust to your column type: text[] -> ANY(...), plain text -> ILIKE
            clauses.append(":pl = ANY(c.product_line)")
            params["pl"] = product_line
        return ("WHERE " + " AND ".join(clauses)) if clauses else ""

    def vector_children(self, query: str, k: int = 20,
                        product_line: str | None = None) -> list[ChildHit]:
        params = {"qvec": str(self.embeddings.embed_query(query)), "k": k}
        sql = f"""
            SELECT c.id, c.parent_id, c.content
            FROM child_chunks c
            {self._where(product_line, params)}
            ORDER BY c.embedding <=> CAST(:qvec AS vector)
            LIMIT :k
        """
        with self.session_factory() as db:
            rows = db.execute(text(sql), params).mappings().all()
        return [{"id": str(r["id"]), "parent_id": str(r["parent_id"]),
                 "content": r["content"]} for r in rows]

    def keyword_children(self, query: str, k: int = 20,
                         product_line: str | None = None) -> list[ChildHit]:
        params = {"q": query, "k": k}
        where = self._where(product_line, params)
        where += (" AND " if where else "WHERE ") + "c.tsv @@ websearch_to_tsquery('english', :q)"
        sql = f"""
            SELECT c.id, c.parent_id, c.content
            FROM child_chunks c
            {where}
            ORDER BY ts_rank(c.tsv, websearch_to_tsquery('english', :q)) DESC
            LIMIT :k
        """
        with self.session_factory() as db:
            rows = db.execute(text(sql), params).mappings().all()
        return [{"id": str(r["id"]), "parent_id": str(r["parent_id"]),
                 "content": r["content"]} for r in rows]

    def fetch_parents(self, parent_ids: list[str]) -> list[Source]:
        if not parent_ids:
            return []
        with self.session_factory() as db:
            rows = db.execute(_PARENTS_SQL, {"ids": parent_ids}).mappings().all()
        by_id = {str(r["id"]): r for r in rows}
        out: list[Source] = []
        for pid in parent_ids:  # preserve ranking order (bug #9)
            r = by_id.get(pid)
            if r:
                out.append({"ref": pid[:8], "parent_id": pid, "doc_id": str(r["doc_id"]) if r["doc_id"] else None,
                            "slug": r["slug"], "title": r["title"],
                            "section": r["section_path"], "content": r["content"]})
        return out

    def product_lines(self) -> set[str]:
        with self.session_factory() as db:
            rows = db.execute(text(
                "SELECT DISTINCT unnest(product_line) FROM documents")).fetchall()  # adjust for text column
        return {r[0] for r in rows if r[0]}


def unique_parents(children: list[ChildHit], limit: int) -> list[str]:
    return list(dict.fromkeys(c["parent_id"] for c in children))[:limit]


def format_sources(sources: list[Source]) -> str:
    return "\n\n".join(
        f"[ref:{s['ref']}] {s['title'] or 'Untitled'} > {s['section'] or 'n/a'}\n{s['content']}"
        for s in sources
    )