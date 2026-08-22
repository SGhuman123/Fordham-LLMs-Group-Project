import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .constants import DATA_ROOT
from .models import Chunk
from .text_utils import _clean_text, _split_text


class SupermarketCorpus:
    def __init__(self, data_root: Path = DATA_ROOT):
        self.data_root = data_root
        self.chunks: List[Chunk] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.chunk_matrix = None
        self.cache_dir = Path(".index_cache")
        self.index_path = self.cache_dir / "vector_index.pkl"
        self.metadata_path = self.cache_dir / "index_metadata.json"
        logging.getLogger("pypdf").setLevel(logging.ERROR)

    @staticmethod
    def _snapshot_paths(paths: Sequence[Path]) -> Dict[str, Any]:
        files: List[Path] = []
        for p in paths:
            if p.is_file() and p.suffix.lower() == ".pdf":
                files.append(p)
                continue
            if p.is_dir():
                files.extend(sorted(x for x in p.rglob("*.pdf") if x.is_file()))
        if not files:
            return {"last_modified": 0.0, "file_count": 0}
        mtimes = [f.stat().st_mtime for f in files]
        return {
            "last_modified": max(mtimes),
            "file_count": len(files),
        }

    def _build_metadata(
        self,
        tickers: Sequence[str] | None,
        doc_types: Sequence[str] | None,
        max_files_per_doc_type: int | None,
        extra_pdf_paths: Sequence[str] | None,
    ) -> Dict[str, Any]:
        selected = sorted(set(tickers or []))
        selected_doc_types = sorted(set(doc_types or []))
        source_dirs: List[Path] = []
        for ticker_dir in sorted(self.data_root.iterdir()):
            if not ticker_dir.is_dir():
                continue
            ticker = ticker_dir.name.upper()
            if selected and ticker not in selected:
                continue
            for doc_dir in sorted(ticker_dir.iterdir()):
                if not doc_dir.is_dir():
                    continue
                doc_type = doc_dir.name
                if selected_doc_types and doc_type not in selected_doc_types:
                    continue
                source_dirs.append(doc_dir)
        return {
            "tickers": selected,
            "doc_types": selected_doc_types,
            "max_files_per_doc_type": max_files_per_doc_type,
            "source_snapshot": self._snapshot_paths(source_dirs),
            "extra_snapshot": self._snapshot_paths([Path(p) for p in (extra_pdf_paths or [])]),
        }

    def _load_from_disk_cache(self, metadata: Dict[str, Any]) -> bool:
        if not self.index_path.exists() or not self.metadata_path.exists():
            return False
        try:
            cached_meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if cached_meta != metadata:
                return False
            with self.index_path.open("rb") as f:
                payload = pickle.load(f)
            self.chunks = payload.get("chunks", [])
            self.vectorizer = payload.get("vectorizer")
            self.chunk_matrix = payload.get("chunk_matrix")
            if self.vectorizer is None or self.chunk_matrix is None:
                return False
            return True
        except Exception:
            return False

    def _save_to_disk_cache(self, metadata: Dict[str, Any]) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "chunks": self.chunks,
                "vectorizer": self.vectorizer,
                "chunk_matrix": self.chunk_matrix,
            }
            with self.index_path.open("wb") as f:
                pickle.dump(payload, f)
            self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except Exception:
            # Cache write failures should never block query functionality.
            pass

    @staticmethod
    def _doc_year_from_name(pdf_file: Path) -> str:
        match = re.search(r"(20\d{2})", pdf_file.name)
        return match.group(1) if match else "Unknown Year"

    def _extract_pdf_structured_text(self, pdf_file: Path) -> str:
        # Prefer table-aware extraction; fallback to plain text extraction.
        try:
            from unstructured.partition.pdf import partition_pdf  # type: ignore[import-not-found]

            elements = partition_pdf(
                filename=str(pdf_file),
                infer_table_structure=True,
                strategy="hi_res",
                extract_images_in_pdf=False,
            )
            lines: List[str] = []
            for e in elements:
                text = str(getattr(e, "text", "") or "").strip()
                if not text:
                    continue
                category = str(getattr(getattr(e, "metadata", None), "category", "") or "")
                prefix = f"[{category}] " if category else ""
                lines.append(prefix + text)
            if lines:
                return _clean_text("\n".join(lines))
        except Exception:
            pass

        try:
            import pdfplumber  # type: ignore[import-not-found]

            parts: List[str] = []
            with pdfplumber.open(str(pdf_file)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        parts.append(page_text)
                    for table in page.extract_tables() or []:
                        table_rows: List[str] = []
                        for row in table or []:
                            clean_row = [str(cell or "").strip() for cell in row]
                            if any(clean_row):
                                table_rows.append(" | ".join(clean_row))
                        if table_rows:
                            parts.append("TABLE:\n" + "\n".join(table_rows))
            if parts:
                return _clean_text("\n".join(parts))
        except Exception:
            pass

        try:
            return _clean_text(" ".join(page.extract_text() or "" for page in PdfReader(str(pdf_file)).pages))
        except Exception:
            return ""

    def build(
        self,
        tickers: Sequence[str] | None = None,
        doc_types: Sequence[str] | None = None,
        max_files_per_doc_type: int | None = None,
        extra_pdf_paths: Sequence[str] | None = None,
    ) -> None:
        metadata = self._build_metadata(
            tickers=tickers,
            doc_types=doc_types,
            max_files_per_doc_type=max_files_per_doc_type,
            extra_pdf_paths=extra_pdf_paths,
        )
        if self._load_from_disk_cache(metadata):
            return

        selected = set(tickers or [])
        selected_doc_types = set(doc_types or [])
        rows: List[Chunk] = []
        pdf_jobs: List[tuple[str, str, Path]] = []

        for ticker_dir in sorted(self.data_root.iterdir()):
            if not ticker_dir.is_dir():
                continue
            ticker = ticker_dir.name.upper()
            if selected and ticker not in selected:
                continue

            for doc_dir in sorted(ticker_dir.iterdir()):
                if not doc_dir.is_dir():
                    continue
                doc_type = doc_dir.name
                if selected_doc_types and doc_type not in selected_doc_types:
                    continue

                files = sorted(doc_dir.glob("*.pdf"))
                if max_files_per_doc_type is not None:
                    files = files[-max_files_per_doc_type:]

                for pdf_file in files:
                    pdf_jobs.append((ticker, doc_type, pdf_file))

        for user_pdf in extra_pdf_paths or []:
            pdf_jobs.append(("USER", "User Upload", Path(user_pdf)))

        def _extract(job: tuple[str, str, Path]) -> tuple[str, str, Path, str]:
            ticker, doc_type, pdf_file = job
            return ticker, doc_type, pdf_file, self._extract_pdf_structured_text(pdf_file)

        max_workers = max(2, min(8, (os.cpu_count() or 4)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            extracted = list(pool.map(_extract, pdf_jobs))

        for ticker, doc_type, pdf_file, cleaned in extracted:
            if not cleaned:
                continue
            year = self._doc_year_from_name(pdf_file)
            doc_summary = f"COMPANY={ticker} | DOCUMENT_TYPE={doc_type} | YEAR={year} | SOURCE={pdf_file.name}"
            for idx, piece in enumerate(_split_text(cleaned)):
                enriched = f"{doc_summary}\n\n{piece}"
                rows.append(
                    Chunk(
                        text=enriched,
                        ticker=ticker,
                        doc_type=doc_type,
                        file_path=str(pdf_file),
                        chunk_id=idx,
                    )
                )

        self.chunks = rows
        if not rows:
            self.vectorizer = None
            self.chunk_matrix = None
            self._save_to_disk_cache(metadata)
            return

        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=25000)
        self.chunk_matrix = self.vectorizer.fit_transform([c.text for c in rows])
        self._save_to_disk_cache(metadata)

    def retrieve(self, query: str, k: int = 8, tickers: Sequence[str] | None = None) -> List[Chunk]:
        if not self.vectorizer or self.chunk_matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.chunk_matrix).flatten()
        order = np.argsort(sims)[::-1]
        out: List[Chunk] = []
        ticker_set = set(tickers or [])
        for idx in order:
            c = self.chunks[idx]
            if ticker_set and c.ticker not in ticker_set:
                continue
            out.append(c)
            if len(out) >= k:
                break
        return out

    def retrieve_hybrid(self, query: str, k: int = 8, tickers: Sequence[str] | None = None) -> List[Chunk]:
        if not self.vectorizer or self.chunk_matrix is None:
            return []
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.chunk_matrix).flatten()
        q = query.lower()
        keyword_terms = [
            "income statement",
            "balance sheet",
            "net income",
            "total revenue",
            "stockholders equity",
            "total assets",
            "inventory",
            "current assets",
            "current liabilities",
            "quick ratio",
            "dupont",
        ]
        wants_framework = any(t in q for t in ["dupont", "quick ratio", "inventory", "debt-to-equity", "ratio"])
        boosts = np.zeros_like(sims)
        if wants_framework:
            for i, c in enumerate(self.chunks):
                t = c.text.lower()
                keyword_hits = sum(1 for term in keyword_terms if term in t)
                if keyword_hits:
                    boosts[i] += 0.15 * keyword_hits
                if any(term in c.doc_type.lower() for term in ["quarterly report", "annual", "filling"]):
                    boosts[i] += 0.25
        combined = sims + boosts
        order = np.argsort(combined)[::-1]
        out: List[Chunk] = []
        ticker_set = set(tickers or [])
        for idx in order:
            c = self.chunks[idx]
            if ticker_set and c.ticker not in ticker_set:
                continue
            out.append(c)
            if len(out) >= k:
                break
        return out
