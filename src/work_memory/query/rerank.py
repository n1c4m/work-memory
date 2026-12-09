"""
Qwen3-Reranker via Ollama /api/generate.

Uses the model's official prompt format with an empty <think> block and
`raw: true`, generates a single token with logprobs, and scores
P(yes) / (P(yes) + P(no)). This yields a graded relevance score in [0, 1]
instead of a binary verdict (with binary verdicts, ties fell back to vector
order and reranking barely changed anything).

The first candidate is scored alone: it tells whether the reranker is
available and, after an idle period, pays the model load (COLD_TIMEOUT_S).
The remaining calls run concurrently (RERANK_CONCURRENCY) within a
wall-clock budget (RERANK_BUDGET_S) that starts once the model has answered,
so a cold start does not consume it. No call may outlive the budget;
candidates not scored in time keep their retrieval order.

If logprobs are unavailable (older Ollama), the generated verdict is used as
a 0/1 score. If the model is unavailable altogether, candidates keep their
retrieval order.
"""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from work_memory.core.config import Settings
from work_memory.core.embedder import resolve_ollama_host

logger = logging.getLogger(__name__)

INSTRUCTION = (
    "Given a question about past meetings or internal documentation, judge "
    "whether the passage helps answer it"
)
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based on the Query and the Instruct provided. Note that the answer can "
    'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
YES = {"yes", "true"}
NO = {"no", "false"}
# The first call after idle loads the model (~3GB) before answering.
COLD_TIMEOUT_S = 120


def build_prompt(query: str, document: str) -> str:
    return (
        f"{PREFIX}<Instruct>: {INSTRUCTION}\n<Query>: {query}\n"
        f"<Document>: {document}{SUFFIX}"
    )


def score_from_response(data: dict) -> float:
    """P(yes) normalized over yes/no from top logprobs, else the verdict."""
    logprobs = data.get("logprobs") or []
    if logprobs:
        p_yes = p_no = 0.0
        for alt in logprobs[0].get("top_logprobs") or []:
            token = alt.get("token", "").strip().lower()
            prob = math.exp(alt.get("logprob", -100.0))
            if token in YES:
                p_yes += prob
            elif token in NO:
                p_no += prob
        if p_yes + p_no > 0:
            return p_yes / (p_yes + p_no)
    verdict = (data.get("response") or "").strip().lower()
    return 1.0 if verdict.startswith(("yes", "true")) else 0.0


class Reranker:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.host = resolve_ollama_host(settings.ollama_host)
        self.model = settings.rerank_model

    def _score(self, client: httpx.Client, query: str, document: str, timeout: float) -> float:
        response = client.post(
            f"{self.host}/api/generate",
            timeout=timeout,
            json={
                "model": self.model,
                "prompt": build_prompt(query, document),
                "raw": True,
                "stream": False,
                "logprobs": True,
                "top_logprobs": 10,
                # Keep the model loaded between searches (avoids a ~3GB cold load).
                "keep_alive": "30m",
                "options": {"temperature": 0, "num_predict": 1},
            },
        )
        response.raise_for_status()
        return score_from_response(response.json())

    def rerank(self, query: str, candidates: list[dict], documents: list[str]) -> bool:
        """Set candidate['rerank_score'] in place. Returns False if the
        reranker is unavailable (candidates left untouched)."""
        if not candidates or not self.model:
            return False
        max_chars = self.settings.rerank_max_chars
        docs = [d[:max_chars] for d in documents]
        with httpx.Client() as client:
            try:
                first = self._score(client, query, docs[0], COLD_TIMEOUT_S)
            except Exception as e:  # noqa: BLE001 — search must survive a broken reranker
                logger.warning("Reranker unavailable (%s); keeping retrieval order", e)
                return False
            scores: list[float | None] = [first]
            deadline = time.monotonic() + self.settings.rerank_budget_s

            def safe_score(doc: str) -> float | None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                try:
                    return self._score(client, query, doc, remaining)
                except Exception as e:  # noqa: BLE001 — one failed call leaves one hit unscored
                    logger.warning("Rerank call failed: %s", e)
                    return None

            workers = max(1, self.settings.rerank_concurrency)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                scores.extend(pool.map(safe_score, docs[1:]))

        for candidate, score in zip(candidates, scores, strict=True):
            candidate["rerank_score"] = round(score, 4) if score is not None else None
        skipped = sum(s is None for s in scores)
        if skipped:
            logger.warning("Rerank budget exhausted: %d/%d candidates unscored", skipped, len(scores))
        return True
