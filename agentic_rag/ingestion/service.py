"""Request-free ingestion service (moved out of helper.py, Week 0 Step 6).

The Catalog agent (Week 7) needs to run ingestion without an HTTP request, so
the body of helper.generate_embedding lives here and takes
(session_factory, embeddings) instead of request.app.state.
"""

import json
import uuid
from typing import List

from sqlalchemy import text
from sqlalchemy.orm import sessionmaker
from langchain_core.embeddings import Embeddings

from multipdf_chat.helper import (
    get_pdf_text,
    find_section,
    get_parent_child_splitters_for,
)

FIND_DOCS = text("""
    SELECT doc_id, slug, title, product_line, storage_path
    FROM documents WHERE slug = ANY(:slugs)
""")

# is_current flags
IS_CURRENT = 1  # fresh copy
SUPERSEDED = 0  # old row


class IngestionService:
    def __init__(self, session_factory: sessionmaker, embeddings: Embeddings):
        self.session_factory = session_factory
        self.embeddings = embeddings

    def ingest_slugs(self, slugs: List[str]) -> List[dict]:
        with self.session_factory() as db:
            docs = db.execute(FIND_DOCS, {"slugs": slugs}).mappings().all()

        results = []
        for doc in docs:
            try:
                raw = get_pdf_text(doc["storage_path"])
                self.ingest_document(
                    raw, doc, ingest_session_id=str(uuid.uuid4())
                )
                results.append({"slug": doc["slug"], "status": "success"})
            except Exception as e:
                results.append(
                    {"slug": doc["slug"], "status": "failed", "message": str(e)}
                )

        found = {d["slug"] for d in docs}
        results += [
            {"slug": s, "status": "failed", "message": "not found"}
            for s in slugs
            if s not in found
        ]
        return results

    def ingest_document(
        self, raw_text: str, doc_row, ingest_session_id: str
    ) -> None:
        """
        Chunk, embed, and upsert one document.

        Ported from helper.generate_embedding:
          request.app.state.embeddings -> self.embeddings
          request.app.state.db()       -> self.session_factory()

        Bugs fixed:
          - #3: no session_id filter (we filter by doc_id instead)
          - #8: is_current flag + supersede old rows in same transaction
        """
        doc_id = doc_row["doc_id"]
        title = doc_row["title"]
        slug = doc_row["slug"]
        product_line = doc_row["product_line"] or []
        product_line_str = (
            ", ".join(product_line)
            if isinstance(product_line, list)
            else str(product_line)
        )

        # Chunk the text (request-free splitters)
        parent_splitter, child_splitter = get_parent_child_splitters_for(
            self.embeddings
        )
        parent_chunks = parent_splitter.split_text(raw_text)

        parent_rows = []
        child_rows = []

        # Process parent and child chunks with identity stamps
        for parent_chunk in parent_chunks:
            parent_id = str(uuid.uuid4())
            section_path = find_section(parent_chunk)
            stamped_parent_content = f"[{title} | {product_line_str}]\n {parent_chunk}"

            parent_rows.append(
                {
                    "id": parent_id,
                    "doc_id": doc_id,
                    "content": stamped_parent_content,
                    "section_path": section_path,
                    "is_current": IS_CURRENT,
                    "metadata": json.dumps(
                        {
                            "ingest_session_id": ingest_session_id,
                            "doc_slug": slug,
                        }
                    ),
                }
            )

            # Child chunks
            child_chunks = child_splitter.split_text(parent_chunk)
            for child_chunk in child_chunks:
                stamped_child_content = f"[{title} | {product_line_str}]\n {child_chunk}"
                child_rows.append(
                    {
                        "id": str(uuid.uuid4()),
                        "parent_id": parent_id,
                        "doc_id": doc_id,
                        "product_line": product_line,
                        "content": stamped_child_content,
                        "section_path": section_path,
                        "is_current": IS_CURRENT,
                        "metadata": json.dumps(
                            {
                                "ingest_session_id": ingest_session_id,
                                "doc_slug": slug,
                                "parent_id": parent_id,
                            }
                        ),
                    }
                )

        # Batch embed child chunks
        contents = [row["content"] for row in child_rows]
        embeddings_list = self.embeddings.embed_documents(contents)

        for child_row, embedding in zip(child_rows, embeddings_list):
            child_row["embedding"] = str(embedding)

        # Write parents + children in a single transaction
        with self.session_factory() as db:
            # Supersede any previous versions of this document
            db.execute(
                text(
                    """
                    UPDATE documents
                    SET status = :superseded, updated_at = NOW()
                    WHERE doc_id = :doc_id AND status != :superseded
                    """
                ),
                {"doc_id": doc_id, "superseded": "superseded"},
            )

            for pr in parent_rows:
                db.execute(
                    text(
                        """
                        INSERT INTO parent_documents
                        (id, doc_id, content, section_path, is_current, metadata)
                        VALUES (:id, :doc_id, :content, :section_path, :is_current, :metadata)
                        """
                    ),
                    {
                        "id": pr["id"],
                        "doc_id": pr["doc_id"],
                        "content": pr["content"],
                        "section_path": pr["section_path"],
                        "is_current": pr["is_current"],
                        "metadata": pr["metadata"],
                    },
                )

            for cr in child_rows:
                db.execute(
                    text(
                        """
                        INSERT INTO child_chunks
                        (id, parent_id, doc_id, product_line, content, embedding, section_path, is_current, metadata)
                        VALUES (:id, :parent_id, :doc_id, :product_line, :content, :embedding, :section_path, :is_current, :metadata)
                        """
                    ),
                    {
                        "id": cr["id"],
                        "parent_id": cr["parent_id"],
                        "doc_id": cr["doc_id"],
                        "product_line": cr["product_line"],
                        "content": cr["content"],
                        "embedding": cr["embedding"],
                        "section_path": cr["section_path"],
                        "is_current": cr["is_current"],
                        "metadata": cr["metadata"],
                    },
                )

            db.commit()