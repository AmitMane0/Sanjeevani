"""
Sanjeevani Triage System - Evidence Retrieval Service
=====================================================
Hybrid retrieval engine optimized for the medical domain:
- BM25 (sparse) for keyword matching on medical terminology
- Dense embeddings (Sentence Transformers) for semantic similarity
- Topic-based filtering using the topic_index.json
- Chunked document indexing with cross-references

Supports dynamic dataset expansion:
- New PDFs, TXTs, or JSONs can be added to the dataset/ directory
- The retriever auto-discovers and indexes new content
"""

import os
import json
import hashlib
import pickle
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.settings import Settings
from app.services.dataset_config import TOPIC_KEYWORDS, DOCUMENT_SOURCES


@dataclass
class EvidenceChunk:
    """A chunk of evidence from the dataset."""
    chunk_id: str
    document_source: str
    document_title: str
    document_filename: str
    topics: list
    text: str
    chunk_index: int
    total_chunks: int
    similarity_score: float = 0.0


class EvidenceRetriever:
    """
    Hybrid retrieval engine for medical evidence.

    Uses BM25-style TF-IDF for keyword matching + dense embeddings
    for semantic similarity. Combined scores give the best of both.
    """

    _cache_dir_name = "cache"
    _cache_file_name = "retriever_index.pkl"
    _cache_meta_name = "retriever_index_meta.json"
    _dense_model = None

    def __init__(self):
        self.chunks: list[EvidenceChunk] = []
        self.chunk_texts: list[str] = []
        self.topic_index: dict = {}
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.dense_embeddings: Optional[np.ndarray] = None
        self.dense_model = None
        self.index_built = False

    def build_index(self):
        """Build the retrieval index from the dataset directory."""
        settings = Settings()
        dataset_dir = settings.DATASET_DIR
        cache_path, meta_path = self._get_cache_paths(dataset_dir)
        dataset_hash = self._compute_dataset_fingerprint(dataset_dir)

        if cache_path.exists() and meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("dataset_hash") == dataset_hash:
                    self._load_cached_index(cache_path)
                    self.index_built = True
                    print(f"[Retriever] Loaded cached index from: {cache_path}")
                    return
            except Exception:
                pass

        print(f"[Retriever] Building index from: {dataset_dir}")

        # Load topic index
        topic_idx_path = dataset_dir / "txt" / "topic_index.json"
        if topic_idx_path.exists():
            with open(topic_idx_path) as f:
                self.topic_index = json.load(f)
                print(f"[Retriever] Loaded topic index: {self.topic_index.get('total_topics', 0)} topics")

        # Build document metadata lookup
        doc_metadata = {}
        for doc in DOCUMENT_SOURCES:
            doc_metadata[doc["filename"]] = {
                "source": doc["source"],
                "title": doc["title"],
                "topics": doc.get("topics", []),
            }

        # Index text files
        txt_dir = dataset_dir / "txt"
        if txt_dir.exists():
            self._index_text_files(txt_dir, doc_metadata, settings)

        # Index PDFs
        pdf_dir = dataset_dir / "pdfs"
        if pdf_dir.exists():
            self._index_pdf_files(pdf_dir, doc_metadata, settings)

        # Check for new files not in the existing dataset
        self._check_for_new_files(dataset_dir)

        # Build retrieval structures
        if self.chunks:
            self._build_tfidf_index()
            self._build_dense_index()
            self.index_built = True
            self._save_cached_index(cache_path, meta_path, dataset_hash)
            print(f"[Retriever] Index built: {len(self.chunks)} chunks from "
                  f"{len(set(c.document_filename for c in self.chunks))} documents")
        else:
            print("[Retriever] WARNING: No content indexed")

    def _index_text_files(self, txt_dir: Path, doc_metadata: dict, settings):
        """Index .txt files into chunks."""
        # Skip topic-specific files and index files (use full document files)
        main_files = []
        for f in txt_dir.glob("*.txt"):
            name = f.name
            # Skip topic-filtered files and index files
            is_main = True
            for topic in TOPIC_KEYWORDS.keys():
                safe_topic = topic.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                if safe_topic in name and not name.startswith("combined_"):
                    is_main = False
                    break
            if is_main and not name.startswith("combined_") and not name.endswith("_index.json"):
                main_files.append(f)

        for txt_file in main_files:
            try:
                with open(txt_file, "r", encoding="utf-8") as f:
                    content = f.read()

                doc_info = doc_metadata.get(txt_file.name, {})
                source = doc_info.get("source", "Unknown")
                title = doc_info.get("title", txt_file.stem)
                topics = doc_info.get("topics", [])

                self._chunk_and_add(
                    text=content,
                    source=source,
                    title=title,
                    filename=txt_file.name,
                    topics=topics,
                    chunk_size=settings.CHUNK_SIZE,
                    overlap=settings.CHUNK_OVERLAP,
                )
            except Exception as e:
                print(f"[Retriever] Error indexing {txt_file.name}: {e}")

    def _index_pdf_files(self, pdf_dir: Path, doc_metadata: dict, settings):
        """Index PDF files that don't have corresponding .txt files."""
        txt_stems = {f.stem for f in (pdf_dir.parent / "txt").glob("*.txt")
                     if not "_Emergency" in f.name and "_Symptom" not in f.name
                     and not f.name.startswith("combined_")}

        for pdf_file in pdf_dir.glob("*.pdf"):
            stem = pdf_file.stem
            if stem not in txt_stems:
                # This PDF doesn't have a txt file, extract and index
                try:
                    import fitz
                    doc = fitz.open(str(pdf_file))
                    text_parts = []
                    for page in doc:
                        text_parts.append(page.get_text())
                    content = "\n".join(text_parts)
                    doc.close()

                    if len(content.strip()) < 100:
                        continue

                    doc_info = doc_metadata.get(pdf_file.name, {})
                    source = doc_info.get("source", "Unknown")
                    title = doc_info.get("title", pdf_file.stem)
                    topics = doc_info.get("topics", [])

                    self._chunk_and_add(
                        text=content,
                        source=source,
                        title=title,
                        filename=pdf_file.name,
                        topics=topics,
                        chunk_size=settings.CHUNK_SIZE,
                        overlap=settings.CHUNK_OVERLAP,
                    )
                except Exception as e:
                    print(f"[Retriever] Error indexing PDF {pdf_file.name}: {e}")

    def _check_for_new_files(self, dataset_dir: Path):
        """Check for any new files added to the dataset directory."""
        # Check for new PDFs
        for pdf_file in dataset_dir.rglob("*.pdf"):
            if pdf_file.stem not in {c.document_filename.replace(".pdf", "") for c in self.chunks}:
                try:
                    import fitz
                    doc = fitz.open(str(pdf_file))
                    content = "\n".join(page.get_text() for page in doc)
                    doc.close()

                    if len(content.strip()) > 100:
                        self._chunk_and_add(
                            text=content,
                            source="Added",
                            title=pdf_file.stem.replace("_", " ").replace("-", " "),
                            filename=pdf_file.name,
                            topics=[],
                            chunk_size=Settings().CHUNK_SIZE,
                            overlap=Settings().CHUNK_OVERLAP,
                        )
                        print(f"[Retriever] Indexed new file: {pdf_file.name}")
                except Exception:
                    pass

    def _chunk_and_add(self, text: str, source: str, title: str,
                       filename: str, topics: list, chunk_size: int, overlap: int):
        """Split text into overlapping chunks and add to index."""
        # Clean text first
        text = text.strip()
        if not text or len(text) < chunk_size // 2:
            return

        # Split into sentences first
        sentences = text.replace("\n\n", " ||| ").replace("\n", " ")
        sentences = [s.strip() for s in sentences.split("|||") if s.strip() and len(s.strip()) > 10]

        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            current_chunk.append(sentence)
            current_length += len(sentence)

            if current_length >= chunk_size:
                chunk_text = " ".join(current_chunk)
                chunks.append(chunk_text)
                # Keep overlap
                overlap_text = " ".join(current_chunk[-3:]) if len(current_chunk) > 3 else ""
                current_chunk = [overlap_text] if overlap_text else []
                current_length = len(overlap_text)

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        for i, chunk_text in enumerate(chunks):
            chunk_id = hashlib.md5(
                f"{filename}:{i}:{chunk_text[:100]}".encode()
            ).hexdigest()[:12]

            self.chunks.append(EvidenceChunk(
                chunk_id=chunk_id,
                document_source=source,
                document_title=title,
                document_filename=filename,
                topics=topics,
                text=chunk_text[:5000],  # Limit chunk size
                chunk_index=i,
                total_chunks=len(chunks),
            ))
            self.chunk_texts.append(chunk_text[:5000])

    def _build_tfidf_index(self):
        """Build TF-IDF (BM25-style) index for keyword matching."""
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=1,
            max_df=0.95,
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.chunk_texts)
        print(f"[Retriever] TF-IDF matrix: {self.tfidf_matrix.shape}")

    def _build_dense_index(self):
        """Build dense embedding index using Sentence Transformers."""
        try:
            from sentence_transformers import SentenceTransformer
            if EvidenceRetriever._dense_model is None:
                print("[Retriever] Loading sentence transformer model...")
                EvidenceRetriever._dense_model = SentenceTransformer("all-MiniLM-L6-v2")
            self.dense_model = EvidenceRetriever._dense_model
            self.dense_embeddings = self.dense_model.encode(
                self.chunk_texts, show_progress_bar=True
            )
            print(f"[Retriever] Dense embeddings: {self.dense_embeddings.shape}")
        except ImportError:
            print("[Retriever] Sentence transformers not available, using TF-IDF only")
        except Exception as e:
            print(f"[Retriever] Error loading dense model: {e}")

    def _get_dense_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            if EvidenceRetriever._dense_model is None:
                print("[Retriever] Loading sentence transformer model...")
                EvidenceRetriever._dense_model = SentenceTransformer("all-MiniLM-L6-v2")
            return EvidenceRetriever._dense_model
        except ImportError:
            return None
        except Exception as e:
            print(f"[Retriever] Error loading dense model: {e}")
            return None

    def _get_cache_paths(self, dataset_dir: Path) -> tuple[Path, Path]:
        cache_dir = Settings().CACHE_DIR / "retriever"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir / self._cache_file_name, cache_dir / self._cache_meta_name

    def _compute_dataset_fingerprint(self, dataset_dir: Path) -> str:
        """Compute a fingerprint for the dataset contents to validate cache freshness."""
        entries = []
        for path in sorted(dataset_dir.rglob("*")):
            if path.is_dir():
                continue
            # Ignore our external cache directory entirely
            if Settings().CACHE_DIR in path.parents:
                continue
            if path.suffix.lower() in {".txt", ".pdf", ".json"}:
                try:
                    stat = path.stat()
                    entries.append((str(path.relative_to(dataset_dir)), stat.st_mtime))
                except OSError:
                    continue
        fingerprint = hashlib.md5(json.dumps(entries, sort_keys=True).encode("utf-8")).hexdigest()
        return fingerprint

    def _load_cached_index(self, cache_path: Path):
        try:
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
            self.chunks = cache.get("chunks", [])
            self.chunk_texts = cache.get("chunk_texts", [])
            self.topic_index = cache.get("topic_index", {})
            self.tfidf_vectorizer = cache.get("tfidf_vectorizer")
            self.tfidf_matrix = cache.get("tfidf_matrix")
            self.dense_embeddings = cache.get("dense_embeddings")
            self.dense_model = None
            self.index_built = True
            print(f"[Retriever] Cached index loaded: {len(self.chunks)} chunks")
        except Exception as e:
            print(f"[Retriever] Failed to load cached index: {e}")

    def _save_cached_index(self, cache_path: Path, meta_path: Path, dataset_hash: str):
        try:
            with open(cache_path, "wb") as f:
                pickle.dump({
                    "chunks": self.chunks,
                    "chunk_texts": self.chunk_texts,
                    "topic_index": self.topic_index,
                    "tfidf_vectorizer": self.tfidf_vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "dense_embeddings": self.dense_embeddings,
                }, f)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"dataset_hash": dataset_hash}, f)
            print(f"[Retriever] Cached index written to: {cache_path}")
        except Exception as e:
            print(f"[Retriever] Failed to save cache: {e}")

    def retrieve(self, query: str, topics: Optional[list] = None,
                 top_k: Optional[int] = None, include_scores: bool = True) -> list[EvidenceChunk]:
        """
        Retrieve relevant evidence chunks for a query.

        Args:
            query: The search query (symptom description, etc.)
            topics: Optional list of topics to filter by
            top_k: Number of results to return
            include_scores: Whether to include similarity scores

        Returns:
            List of EvidenceChunk objects sorted by relevance
        """
        if not self.index_built or not self.chunks:
            return []

        if top_k is None:
            top_k = Settings().TOP_K

        # Filter by topics if provided
        candidate_indices = list(range(len(self.chunks)))

        if topics:
            topic_lower = [t.lower() for t in topics]
            topic_keywords = set()
            for topic in topics:
                kw_list = TOPIC_KEYWORDS.get(topic, [])
                topic_keywords.update(kw.lower() for kw in kw_list)

            filtered = []
            for idx in candidate_indices:
                chunk = self.chunks[idx]
                text_lower = chunk.text.lower()
                if any(kw in text_lower for kw in topic_keywords):
                    filtered.append(idx)
            if filtered:
                candidate_indices = filtered

        # TF-IDF scoring
        try:
            query_tfidf = self.tfidf_vectorizer.transform([query])
            tfidf_scores = cosine_similarity(query_tfidf, self.tfidf_matrix).flatten()
        except Exception:
            tfidf_scores = np.zeros(len(self.chunks))

        # Dense embedding scoring
        dense_scores = np.zeros(len(self.chunks))
        if self.dense_embeddings is not None:
            try:
                if self.dense_model is None:
                    self.dense_model = self._get_dense_model()
                if self.dense_model is not None:
                    query_embedding = self.dense_model.encode([query])
                    dense_scores = cosine_similarity(query_embedding, self.dense_embeddings).flatten()
            except Exception:
                pass

        # Hybrid scoring: weighted combination
        alpha = 0.6  # Weight for dense embeddings
        combined_scores = alpha * dense_scores + (1 - alpha) * tfidf_scores

        # Only consider candidate indices
        for i in range(len(self.chunks)):
            if i not in candidate_indices:
                combined_scores[i] = 0

        # Get top-k results
        top_indices = np.argsort(combined_scores)[::-1][:top_k]

        results = []
        threshold = Settings().SIMILARITY_THRESHOLD
        for idx in top_indices:
            if combined_scores[idx] >= threshold:
                chunk = self.chunks[idx].__dict__.copy() if include_scores else self.chunks[idx]
                if include_scores:
                    chunk["similarity_score"] = float(combined_scores[idx])
                    chunk["tfidf_score"] = float(tfidf_scores[idx])
                    chunk["dense_score"] = float(dense_scores[idx])
                results.append(chunk)

        return results

    def get_evidence_for_symptoms(self, symptoms: list, language: str = "en",
                                   top_k: Optional[int] = None) -> list:
        """
        Get evidence for a list of symptoms.

        Builds a comprehensive query from symptom keywords and retrieves
        relevant evidence across all topics.
        """
        # Ensure all symptoms are strings
        safe_symptoms = []
        for s in symptoms:
            if isinstance(s, dict):
                safe_symptoms.append(s.get("flag", str(s)))
            else:
                safe_symptoms.append(str(s))
                
        # Build query from symptoms
        symptom_query = " ".join(safe_symptoms)
        symptom_query += " emergency warning signs red flags assessment guidance"

        # Identify relevant topics
        relevant_topics = []
        symptom_text = " ".join(s.lower() for s in safe_symptoms)

        for topic, keywords in TOPIC_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw.lower() in symptom_text)
            if score > 0:
                relevant_topics.append(topic)

        # Also check for age-specific topics
        if "child" in symptom_text or "infant" in symptom_text or "baby" in symptom_text:
            relevant_topics.append("Maternal and child health")

        # Retrieve evidence
        evidence = self.retrieve(
            query=symptom_query,
            topics=relevant_topics if relevant_topics else None,
            top_k=top_k,
        )

        return evidence

    def get_stats(self) -> dict:
        """Return index statistics."""
        docs = set(c.document_filename for c in self.chunks)
        return {
            "total_chunks": len(self.chunks),
            "total_documents": len(docs),
            "has_dense_index": self.dense_model is not None,
            "sources": list(set(c.document_source for c in self.chunks)),
        }
