# Copyright © 2025-2026 Cognizant Technology Solutions Corp, www.cognizant.com.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# END COPYRIGHT

import logging
import os
import re
from typing import Any
from typing import Dict
from typing import List
from typing import Union

from neuro_san.interfaces.coded_tool import CodedTool

HERE = os.path.dirname(__file__)

# Two "vector stores" backed by the attached underwriting corpora.
CORPORA = {
    "vec1": ("full_underwriting_RAG.txt", "Depression Underwriting RAG Dataset"),
    "vec2": ("Mental_Health_Rules_Complete.txt", "Mental Health Underwriting Rules"),
}

WORD_RE = re.compile(r"[a-z0-9]+")
STOP = {
    "the", "and", "for", "are", "with", "what", "how", "is", "of", "to", "a", "an",
    "in", "on", "or", "if", "as", "be", "at", "by", "this", "that", "any", "all",
}


class RetrieveTool(CodedTool):
    """
    Keyword-scored retrieval over the attached underwriting corpora so the
    RetrievalAgent is grounded in real guidelines instead of fabricating them.

    Args:
      query (str): retrieval question.
      store (str): "vec1" (full underwriting RAG) or "vec2" (mental health rules).
      k (str/int): number of excerpts to return (default 2).
    """

    _cache: Dict[str, List[Dict[str, str]]] = {}

    @staticmethod
    def _tokens(text: str) -> List[str]:
        return [t for t in WORD_RE.findall(text.lower()) if t not in STOP and len(t) > 2]

    def _chunks(self, store: str) -> List[Dict[str, str]]:
        if store in RetrieveTool._cache:
            return RetrieveTool._cache[store]
        filename, _ = CORPORA[store]
        path = os.path.join(HERE, filename)
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read()
        # Split on the "===" banner separators; fall back to blank-line blocks.
        blocks = re.split(r"\n=+\n", raw)
        chunks: List[Dict[str, str]] = []
        title = "INTRO"
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            for para in re.split(r"\n\s*\n", block):
                para = para.strip()
                if len(para) < 8:
                    if para:
                        title = para
                    continue
                first = para.splitlines()[0][:80]
                chunks.append({"section": title, "title": first, "text": para})
                if para == block.strip().splitlines()[0]:
                    title = first
        RetrieveTool._cache[store] = chunks
        return chunks

    async def async_invoke(self, args: Dict[str, Any], sly_data: Dict[str, Any]) -> Union[Dict[str, Any], str]:
        logger = logging.getLogger(self.__class__.__name__)
        query = str(args.get("query", "")).strip()
        store = str(args.get("store", "vec1")).lower()
        try:
            k = max(1, int(args.get("k", 2) or 2))
        except (TypeError, ValueError):
            k = 2
        if not query:
            return "Missing required input: 'query'."
        if store not in CORPORA:
            store = "vec1"

        q_terms = set(self._tokens(query))
        chunks = self._chunks(store)
        scored = []
        for idx, ch in enumerate(chunks):
            terms = self._tokens(ch["text"])
            overlap = sum(1 for t in terms if t in q_terms)
            if overlap:
                score = round(overlap / (len(q_terms) or 1), 3)
                scored.append((score, idx, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        _, label = CORPORA[store]
        results = [
            {
                "citation": f"{label} | {ch['section']} | {ch['title']}",
                "relevance_score": score,
                "excerpt": ch["text"][:700],
            }
            for score, _, ch in scored[:k]
        ]
        logger.info("RetrieveTool store=%s k=%d hits=%d", store, k, len(results))
        return {"store": store, "source": label, "results": results}
