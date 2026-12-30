from dataclasses import dataclass

from services.text_splitter import TextChunk


@dataclass
class SearchResult:
    chunk: TextChunk
    score: float
