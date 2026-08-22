from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Chunk:
    text: str
    ticker: str
    doc_type: str
    file_path: str
    chunk_id: int


@dataclass
class AnalystAnswer:
    mode: str
    answer: str
    citations: List[Dict[str, str]]
    debug: Dict[str, str]
