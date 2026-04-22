import json
import re
from pathlib import Path
from typing import List

from rank_bm25 import BM25Okapi


class KnowledgeBase:

    def __init__(self, kb_path: str = "knowledge_base.json"):
        kb_file = Path(kb_path)
        if not kb_file.exists():
            # Allow callers from different working directories
            kb_file = Path(__file__).parent / kb_path
        with open(kb_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.chunks: List[dict] = data["chunks"]
        self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        """Lowercase, strip punctuation, split on whitespace."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return text.split()

    def _build_index(self) -> None:
        corpus = [self._tokenize(chunk["content"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        """
        Return the top-k most relevant knowledge-base chunks for *query*.

        Returns a list of plain-text content strings, ready to be injected
        into an LLM system prompt as context.
        """
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        return [
            f"[{self.chunks[i]['title']}]\n{self.chunks[i]['content']}"
            for i in ranked_indices
        ]
