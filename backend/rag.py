import os
import sys
import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import fitz
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models
from rank_bm25 import BM25Okapi
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    GROQ_API_KEY,
    HF_TOKEN,
    QDRANT_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
    LLM_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    RERANK_TOP_K,
    UPLOAD_FOLDER,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class HeavyRAG:
    """
    Production-grade Heavy RAG system using Qdrant (local), BM25, BGE-M3 embeddings,
    BGE reranker, and Groq LLM.
    """

    def __init__(self):
        """Initialize all components, load models, and restore existing state."""
        logger.info("Initializing HeavyRAG...")
        self.upload_folder = Path(UPLOAD_FOLDER)
        self.upload_folder.mkdir(parents=True, exist_ok=True)

        self._initialize_clients()
        self._initialize_models()
        self._initialize_collection()

        self.bm25: Optional[BM25Okapi] = None
        self.chunks_metadata: List[Dict[str, Any]] = []

        self._load_existing_chunks()
        self._rebuild_bm25()
        logger.info("HeavyRAG initialization complete.")

    def _initialize_clients(self) -> None:
        """Initialize Qdrant and Groq clients."""
        lock_file = Path(QDRANT_PATH) / ".lock"
        if lock_file.exists():
            lock_file.unlink()
            logger.warning("Removed stale Qdrant lock file.")
        try:
            self.qdrant_client = QdrantClient(path=str(QDRANT_PATH))
            logger.info(f"Qdrant client initialized at {QDRANT_PATH}")
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant client: {e}")
            raise

        try:
            self.groq_client = Groq(api_key=GROQ_API_KEY)
            logger.info("Groq client initialized.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            raise

    def _initialize_models(self) -> None:
        """Load embedding model and reranker."""
        try:
            self.embedding_model = SentenceTransformer(
                EMBEDDING_MODEL,
                token=HF_TOKEN if HF_TOKEN else None,
                trust_remote_code=True
            )
            logger.info(f"Embedding model {EMBEDDING_MODEL} loaded.")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

        try:
            self.reranker = CrossEncoder(
                RERANKER_MODEL,
                max_length=512,
                trust_remote_code=True
            )
            logger.info(f"Reranker model {RERANKER_MODEL} loaded.")
        except Exception as e:
            logger.error(f"Failed to load reranker model: {e}")
            raise

    def _initialize_collection(self) -> None:
        """Create Qdrant collection if it does not exist."""
        collections = self.qdrant_client.get_collections().collections
        exists = any(c.name == COLLECTION_NAME for c in collections)

        if not exists:
            vector_size = self.embedding_model.get_sentence_embedding_dimension()
            logger.info(f"Creating collection {COLLECTION_NAME} with size {vector_size}")
            self.qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=qdrant_models.VectorParams(
                    size=vector_size,
                    distance=qdrant_models.Distance.COSINE
                )
            )
        else:
            logger.info(f"Collection {COLLECTION_NAME} already exists.")

    def _load_existing_chunks(self) -> None:
        """Load all chunks from Qdrant and rebuild chunks_metadata list."""
        self.chunks_metadata = []
        next_offset = None
        try:
            while True:
                scroll_result = self.qdrant_client.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=100,
                    offset=next_offset,
                    with_payload=True
                )
                points = scroll_result[0]
                if not points:
                    break
                for point in points:
                    payload = point.payload
                    self.chunks_metadata.append({
                        "id": point.id,
                        "text": payload.get("text", ""),
                        "document": payload.get("document", ""),
                        "page": payload.get("page", 0),
                        "source": payload.get("source", "")
                    })
                next_offset = scroll_result[1]
                if next_offset is None:
                    break
            logger.info(f"Loaded {len(self.chunks_metadata)} existing chunks from Qdrant.")
        except Exception as e:
            logger.error(f"Error loading existing chunks: {e}")

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Extract text from PDF using PyMuPDF with pdfplumber fallback.
        """
        pages = []
        try:
            doc = fitz.open(pdf_path)
            for page_num, page in enumerate(doc, start=1):
                text = self.clean_text(page.get_text())
                if not text.strip():
                    # Try pdfplumber as fallback
                    try:
                        import pdfplumber
                        with pdfplumber.open(pdf_path) as pdf:
                            pl_page = pdf.pages[page_num - 1]
                            extracted = pl_page.extract_text() or ""
                            text = self.clean_text(extracted)
                            if text.strip():
                                logger.info(f"pdfplumber used for page {page_num}")
                    except Exception as pl_err:
                        logger.warning(f"pdfplumber failed for page {page_num}: {pl_err}")
                if not text.strip():
                    # Try OCR if tesseract is available
                    try:
                        import pytesseract
                        from PIL import Image
                        import io
                        pix = page.get_pixmap(dpi=200)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        text = self.clean_text(pytesseract.image_to_string(img))
                        if text.strip():
                            logger.info(f"OCR used for page {page_num}")
                    except Exception as ocr_err:
                        logger.warning(f"OCR failed for page {page_num}: {ocr_err}")
                if text.strip():
                    pages.append({"page": page_num, "text": text})
            doc.close()
            logger.info(f"Extracted {len(pages)} pages from {pdf_path}")
        except Exception as e:
            logger.error(f"Failed to extract text from {pdf_path}: {e}")
            raise
        return pages

    def clean_text(self, text: str) -> str:
        """Normalize whitespace and clean text."""
        if not text:
            return ""
        text = " ".join(text.split())
        return text.strip()

    def chunk_document(
        self,
        pages: List[Dict[str, Any]],
        document_name: str
    ) -> List[Dict[str, Any]]:
        """
        Split document pages into overlapping chunks using RecursiveCharacterTextSplitter.

        Args:
            pages: List of page dicts with 'page' and 'text'.
            document_name: Name of the source document.

        Returns:
            List of chunk dicts with metadata: text, document, page, chunk_id, source.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
            length_function=len
        )

        chunks = []
        chunk_counter = 0
        for page in pages:
            page_num = page["page"]
            page_text = page["text"]
            if not page_text.strip():
                continue
            page_chunks = splitter.split_text(page_text)
            for chunk_text in page_chunks:
                chunk_text = self.clean_text(chunk_text)
                if not chunk_text:
                    continue
                chunk_id = self.generate_uuid()
                chunks.append({
                    "text": chunk_text,
                    "document": document_name,
                    "page": page_num,
                    "chunk_id": chunk_id,
                    "source": str(self.upload_folder / document_name)
                })
                chunk_counter += 1
        logger.info(f"Created {chunk_counter} chunks from {document_name}")
        return chunks

    def embed(self, text: str) -> List[float]:
        """Generate normalized embedding for a text string."""
        if not text:
            raise ValueError("Cannot embed empty text.")
        embedding = self.embedding_model.encode([text], normalize_embeddings=True)[0]
        return embedding.tolist()

    def upload_document(self, pdf_path: str) -> Dict[str, Any]:
        """
        Process and index a PDF document.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Dict with status and number of chunks indexed.
        """
        logger.info(f"Uploading document: {pdf_path}")
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        document_name = os.path.basename(pdf_path)

        pages = self.extract_text_from_pdf(pdf_path)
        chunks = self.chunk_document(pages, document_name)

        if not chunks:
            raise ValueError("No text content extracted from PDF.")

        points = []
        for chunk in chunks:
            emb = self.embed(chunk["text"])
            point_id = chunk["chunk_id"]
            points.append(
                qdrant_models.PointStruct(
                    id=point_id,
                    vector=emb,
                    payload={
                        "text": chunk["text"],
                        "document": chunk["document"],
                        "page": chunk["page"],
                        "source": chunk["source"],
                        "chunk_id": point_id,
                    }
                )
            )

        try:
            self.qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            logger.info(f"Inserted {len(points)} points into Qdrant.")
        except Exception as e:
            logger.error(f"Failed to upsert points: {e}")
            raise

        for chunk in chunks:
            self.chunks_metadata.append({
                "id": chunk["chunk_id"],
                "text": chunk["text"],
                "document": chunk["document"],
                "page": chunk["page"],
                "source": chunk["source"]
            })

        self._rebuild_bm25()

        return {"status": "success", "chunks": len(chunks)}

    def tokenize(self, text: str) -> List[str]:
        """Simple tokenizer for BM25: lowercase, keep alphanumeric."""
        import re
        tokens = re.findall(r"\w+", text.lower())
        return tokens

    def _rebuild_bm25(self) -> None:
        """Rebuild BM25 index from current chunks_metadata."""
        if not self.chunks_metadata:
            self.bm25 = None
            logger.info("BM25 index cleared (no chunks).")
            return
        corpus = [chunk["text"] for chunk in self.chunks_metadata]
        tokenized_corpus = [self.tokenize(doc) for doc in corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 rebuilt with {len(self.chunks_metadata)} documents.")

    def search_bm25(self, question: str) -> List[Dict[str, Any]]:
        """
        Retrieve top TOP_K chunks using BM25.

        Args:
            question: User query.

        Returns:
            List of chunk dicts with metadata.
        """
        if not self.bm25 or not self.chunks_metadata:
            logger.warning("BM25 index is empty.")
            return []
        tokenized_query = self.tokenize(question)
        scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:TOP_K]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk = self.chunks_metadata[idx].copy()
                chunk["bm25_score"] = float(scores[idx])
                results.append(chunk)
        return results

    def search_dense(self, question: str) -> List[Dict[str, Any]]:
        """
        Retrieve top TOP_K chunks using dense vector search.

        Args:
            question: User query.

        Returns:
            List of chunk dicts with metadata.
        """
        if not self.chunks_metadata:
            return []
        q_emb = self.embed(question)
        try:
            search_result = self.qdrant_client.search(
                collection_name=COLLECTION_NAME,
                query_vector=q_emb,
                limit=TOP_K,
                with_payload=True
            )
        except Exception as e:
            logger.error(f"Dense search failed: {e}")
            return []

        results = []
        for hit in search_result:
            payload = hit.payload
            results.append({
                "id": hit.id,
                "text": payload.get("text", ""),
                "document": payload.get("document", ""),
                "page": payload.get("page", 0),
                "source": payload.get("source", ""),
                "dense_score": hit.score
            })
        return results

    def hybrid_search(self, question: str) -> List[Dict[str, Any]]:
        """
        Combine BM25 and dense search results and remove duplicates.

        Args:
            question: User query.

        Returns:
            Merged list of unique chunks (by chunk id).
        """
        dense_results = self.search_dense(question)
        bm25_results = self.search_bm25(question)

        merged = {}
        for r in dense_results:
            chunk_id = r["id"]
            merged[chunk_id] = r
        for r in bm25_results:
            chunk_id = r["id"]
            if chunk_id in merged:
                merged[chunk_id]["bm25_score"] = r.get("bm25_score", 0.0)
            else:
                merged[chunk_id] = r
        return list(merged.values())

    def rerank(self, question: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rerank chunks using CrossEncoder and return top RERANK_TOP_K.

        Args:
            question: User query.
            chunks: List of chunk dicts.

        Returns:
            Reranked list of chunks (top RERANK_TOP_K).
        """
        if not chunks:
            return []
        pairs = [(question, chunk["text"]) for chunk in chunks]
        scores = self.reranker.predict(pairs)
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [chunk for chunk, _ in scored_chunks[:RERANK_TOP_K]]
        logger.info(f"Reranked {len(chunks)} chunks -> top {len(top_chunks)}")
        return top_chunks

    def build_prompt(self, context: str, question: str) -> str:
        """
        Build a strict prompt that forces answer from context only.

        Args:
            context: Concatenated context string with citations.
            question: User query.

        Returns:
            Formatted prompt string.
        """
        return f"""You are a helpful assistant that answers strictly based on the provided context.
If the answer cannot be found in the context, respond with:
"I couldn't find this information in the uploaded documents."
Never use prior knowledge or hallucinate.
Always cite the source document and page number for each fact.

Context:
{context}

Question: {question}
Answer:"""

    def ask_llm(self, prompt: str) -> str:
        """
        Call Groq LLM and return the answer.

        Args:
            prompt: Full prompt string.

        Returns:
            LLM answer text.
        """
        try:
            response = self.groq_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=1024
            )
            answer = response.choices[0].message.content.strip()
            return answer
        except Exception as e:
            logger.error(f"Groq LLM call failed: {e}")
            return "An error occurred while generating the answer."

    def query(self, question: str) -> Dict[str, Any]:
        """
        End-to-end query: hybrid search, rerank, build context, ask LLM.

        Args:
            question: User query.

        Returns:
            Dict with answer and list of sources.
        """
        if not question.strip():
            return {"answer": "Please provide a question.", "sources": []}

        candidates = self.hybrid_search(question)
        if not candidates:
            return {"answer": "No relevant documents found. Please upload a PDF first.", "sources": []}

        top_chunks = self.rerank(question, candidates)

        context_parts = []
        sources = []
        for chunk in top_chunks:
            doc_name = chunk.get("document", "Unknown")
            page_num = chunk.get("page", "?")
            context_parts.append(f"[Document: {doc_name}, Page: {page_num}]\n{chunk['text']}")
            sources.append({"document": doc_name, "page": page_num})

        context = "\n\n".join(context_parts)
        prompt = self.build_prompt(context, question)
        answer = self.ask_llm(prompt)

        unique_sources = []
        seen = set()
        for src in sources:
            key = (src["document"], src["page"])
            if key not in seen:
                seen.add(key)
                unique_sources.append(src)

        return {"answer": answer, "sources": unique_sources}

    def delete_document(self, document_name: str) -> Dict[str, Any]:
        """
        Delete a document by name: remove from Qdrant, metadata, BM25, and file.

        Args:
            document_name: Name of the document to delete.

        Returns:
            Status dict.
        """
        logger.info(f"Deleting document: {document_name}")
        try:
            point_ids = []
            next_offset = None
            while True:
                scroll_result = self.qdrant_client.scroll(
                    collection_name=COLLECTION_NAME,
                    scroll_filter=qdrant_models.Filter(
                        must=[
                            qdrant_models.FieldCondition(
                                key="document",
                                match=qdrant_models.MatchValue(value=document_name)
                            )
                        ]
                    ),
                    limit=100,
                    offset=next_offset,
                    with_payload=False
                )
                points = scroll_result[0]
                if not points:
                    break
                point_ids.extend([p.id for p in points])
                next_offset = scroll_result[1]
                if next_offset is None:
                    break
            if point_ids:
                self.qdrant_client.delete(
                    collection_name=COLLECTION_NAME,
                    points_selector=qdrant_models.PointIdsList(points=point_ids)
                )
                logger.info(f"Deleted {len(point_ids)} points from Qdrant.")
        except Exception as e:
            logger.error(f"Failed to delete points from Qdrant: {e}")
            raise

        self.chunks_metadata = [
            chunk for chunk in self.chunks_metadata
            if chunk.get("document") != document_name
        ]

        self._rebuild_bm25()

        file_path = self.upload_folder / document_name
        if file_path.exists():
            file_path.unlink()
            logger.info(f"Deleted file: {file_path}")

        return {"status": "success", "deleted_document": document_name}

    def list_documents(self) -> List[str]:
        """List all uploaded PDF documents."""
        try:
            files = [f.name for f in self.upload_folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf"]
            return sorted(files)
        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []

    @staticmethod
    def generate_uuid() -> str:
        """Generate a random UUID string."""
        return str(uuid.uuid4())


rag = HeavyRAG()