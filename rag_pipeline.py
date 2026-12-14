
import re
import json
import hashlib
from pathlib import Path
from collections import defaultdict

import yaml
import fitz
import chromadb

from docx import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import DATA_DIR, CHROMA_DIR, EMBEDDING_MODEL, TOP_K


# --------------------------------------------------
# 1. INITIALIZE COMPONENTS
# --------------------------------------------------

class RAGPipeline:

    def __init__(self):
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        self.collection = self.chroma_client.get_or_create_collection(
            name="company_documents",
            metadata={"hnsw:space": "cosine"}
        )

        self.bm25_indexes = {}
        self.role_chunks = defaultdict(list)

    # --------------------------------------------------
    # 2. LOAD DOCUMENTS
    # --------------------------------------------------

    def load_document(self, file_path):

        file_path = Path(file_path)
        extension = file_path.suffix.lower()

        if extension == ".pdf":
            with fitz.open(file_path) as pdf:
                text = "\n".join(page.get_text() for page in pdf)

        elif extension == ".docx":
            document = Document(file_path)
            parts = []

            for paragraph in document.paragraphs:
                if paragraph.text.strip():
                    parts.append(paragraph.text)

            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(
                        cell.text.strip() for cell in row.cells
                    ))

            text = "\n".join(parts)

        elif extension in [".md", ".txt"]:
            text = file_path.read_text(encoding="utf-8")

        else:
            return None

        return self.parse_document(file_path, text)

    # --------------------------------------------------
    # 3. EXTRACT METADATA
    # --------------------------------------------------

    def parse_document(self, file_path, text):

        metadata = {}
        body = text

        # YAML frontmatter
        match = re.match(
            r"\A---\s*\n(.*?)\n---\s*\n?",
            text,
            flags=re.DOTALL
        )

        if match:
            try:
                parsed = yaml.safe_load(match.group(1))
                if isinstance(parsed, dict):
                    metadata = parsed
            except yaml.YAMLError:
                metadata = {}

            body = text[match.end():]

        # Missing or invalid access rules = deny all
        allowed_roles = metadata.get("allowed_roles", [])

        if not isinstance(allowed_roles, list):
            allowed_roles = []

        allowed_roles = [
            role for role in allowed_roles
            if isinstance(role, str) and role.strip()
        ]

        doc_id = metadata.get("doc_id") or file_path.stem

        return {
            "doc_id": str(doc_id),
            "title": str(metadata.get("title", file_path.stem)),
            "department": str(metadata.get("department", "unknown")),
            "sensitivity": str(metadata.get("sensitivity", "restricted")),
            "allowed_roles": sorted(set(allowed_roles)),
            "content": body.strip()
        }

    # --------------------------------------------------
    # 4. STRUCTURE-AWARE CHUNKING
    # --------------------------------------------------

    def chunk_document(self, document):

        content = document["content"]

        chunks = []
        current_path = []
        current_text = []

        def save_chunk():
            text = "\n".join(current_text).strip()

            if not text:
                return

            heading_path = " > ".join(current_path) or "General"

            chunks.append({
                "text": text,
                "heading_path": heading_path
            })

        for line in content.splitlines():

            heading = re.match(r"^(#{1,6})\s+(.+)$", line.strip())

            if heading:
                save_chunk()
                current_text.clear()

                level = len(heading.group(1))
                title = heading.group(2).strip()

                current_path = current_path[:level - 1]
                current_path.append(title)

            else:
                current_text.append(line)

        save_chunk()

        # Fallback for documents without headings
        if not chunks and content.strip():
            chunks.append({
                "text": content.strip(),
                "heading_path": "General"
            })

        return chunks

    # --------------------------------------------------
    # 5. CREATE AND STORE CHUNKS
    # --------------------------------------------------

    def ingest_document(self, file_path):

        document = self.load_document(file_path)

        if document is None:
            return 0

        chunks = self.chunk_document(document)

        if not document["allowed_roles"]:
            print(
                f"DENY: {document['doc_id']} has no valid access rules."
            )
            return 0

        records = []

        for index, chunk in enumerate(chunks):

            chunk_id = f"{document['doc_id']}:{index}"

            for role in document["allowed_roles"]:

                records.append({
                    "id": f"{chunk_id}:{role}",
                    "chunk_id": chunk_id,
                    "text": chunk["text"],
                    "role": role,
                    "metadata": {
                        "doc_id": document["doc_id"],
                        "title": document["title"],
                        "department": document["department"],
                        "sensitivity": document["sensitivity"],
                        "heading_path": chunk["heading_path"],
                        "chunk_id": chunk_id,
                        "allowed_role": role
                    }
                })

        if not records:
            return 0

        embeddings = self.embedding_model.encode(
            [record["text"] for record in records],
            normalize_embeddings=True
        ).tolist()

        self.collection.upsert(
            ids=[record["id"] for record in records],
            documents=[record["text"] for record in records],
            embeddings=embeddings,
            metadatas=[record["metadata"] for record in records]
        )

        return len(records)

    # --------------------------------------------------
    # 6. INGEST ENTIRE DIRECTORY
    # --------------------------------------------------

    def ingest_directory(self):

        supported_extensions = {".pdf", ".docx", ".txt", ".md"}
        total = 0

        for file_path in Path(DATA_DIR).rglob("*"):

            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:

                count = self.ingest_document(file_path)
                total += count

                print(
                    f"Processed: {file_path.name} | "
                    f"Stored role-specific chunks: {count}"
                )

        print(f"\nTotal stored records: {total}")

    # --------------------------------------------------
    # 7. SEMANTIC SEARCH
    # --------------------------------------------------

    def semantic_search(self, question, user_role, top_k=TOP_K):

        query_embedding = self.embedding_model.encode(
            question,
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"allowed_role": user_role},
            include=["documents", "metadatas", "distances"]
        )

        output = []

        if not results["ids"] or not results["ids"][0]:
            return output

        for i, chunk_id in enumerate(results["ids"][0]):

            distance = results["distances"][0][i]

            output.append({
                "id": chunk_id,
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "semantic_score": 1 - distance
            })

        return output

    # --------------------------------------------------
    # 8. KEYWORD SEARCH (BM25)
    # --------------------------------------------------

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b\w+\b", text.lower())

    def keyword_search(self, question, user_role, top_k=TOP_K):

        # Retrieve only this role's authorized records
        results = self.collection.get(
            where={"allowed_role": user_role},
            include=["documents", "metadatas"]
        )

        documents = results["documents"]
        metadatas = results["metadatas"]
        ids = results["ids"]

        if not documents:
            return []

        tokens = [self.tokenize(doc) for doc in documents]
        bm25 = BM25Okapi(tokens)

        scores = bm25.get_scores(self.tokenize(question))
        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        output = []

        for index in ranked[:top_k]:

            if scores[index] <= 0:
                continue

            output.append({
                "id": ids[index],
                "text": documents[index],
                "metadata": metadatas[index],
                "keyword_score": float(scores[index])
            })

        return output

    # --------------------------------------------------
    # 9. HYBRID SEARCH USING RRF
    # --------------------------------------------------

    def hybrid_search(self, question, user_role, top_k=TOP_K):

        semantic = self.semantic_search(
            question, user_role, top_k=top_k
        )

        keyword = self.keyword_search(
            question, user_role, top_k=top_k
        )

        combined = {}

        def add_results(results, source):

            for rank, item in enumerate(results, start=1):

                chunk_id = item["id"]

                if chunk_id not in combined:
                    combined[chunk_id] = {
                        **item,
                        "semantic_score": 0.0,
                        "keyword_score": 0.0,
                        "rrf_score": 0.0
                    }

                combined[chunk_id]["rrf_score"] += (
                    1 / (60 + rank)
                )

                if source == "semantic":
                    combined[chunk_id]["semantic_score"] = (
                        item["semantic_score"]
                    )

                else:
                    combined[chunk_id]["keyword_score"] = (
                        item["keyword_score"]
                    )

        add_results(semantic, "semantic")
        add_results(keyword, "keyword")

        ranked = sorted(
            combined.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        return ranked[:top_k]


if __name__ == "__main__":

    pipeline = RAGPipeline()

    print("Starting document ingestion...")
    pipeline.ingest_directory()

    print("\nTesting hybrid retrieval...")

    results = pipeline.hybrid_search(
        question="What is the daily meal limit when travelling?",
        user_role="employee"
    )

    for result in results:
        print("\nDocument:", result["metadata"]["doc_id"])
        print("Heading:", result["metadata"]["heading_path"])
        print("RRF score:", round(result["rrf_score"], 5))
        print("Content:", result["text"][:200])
