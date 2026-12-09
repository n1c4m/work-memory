"""
Chunker — split transcripts and documents into overlapping chunks.

Units are *lines*: a transcript line is a speaker turn ("Me: [01:23] ..."),
a document line is a block (paragraph, list item, table row). Lines are
packed greedily up to `chunk_size` tokens with ~`chunk_overlap` tokens of
trailing context carried into the next chunk.

Lines longer than `chunk_size` are split into sentences, and sentences that
are still too long (tables, minified text) into fixed token windows, so no
chunk ever exceeds the budget (the embedder would silently truncate it).
In a transcript, every piece of a split turn keeps the speaker label of the
turn: a chunk cut from the middle of a long turn still says who is speaking.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import tiktoken

logger = logging.getLogger(__name__)

ENCODING = tiktoken.get_encoding("cl100k_base")

# "Me: [00:12] ...", "Speaker A: ...", "Noémie Martin: ...", "[John Smith] ..."
_SPEAKER_PATTERNS = (
    re.compile(r"^([^\W\d_][\w'’\- ]{0,40}?):\s"),
    re.compile(r"^\[([^\W\d_][\w'’\- ]{0,40}?)\]\s"),
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Chunk:
    text: str
    index: int
    token_count: int
    speakers: list[str]


def _n_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def _token_windows(text: str, size: int) -> list[str]:
    tokens = ENCODING.encode(text)
    return [ENCODING.decode(tokens[i : i + size]) for i in range(0, len(tokens), size)]


def _speaker_label(line: str) -> str:
    """The leading speaker label of a turn ("Me: ", "[John Smith] "), or ""."""
    for pattern in _SPEAKER_PATTERNS:
        match = pattern.match(line)
        if match:
            return match.group(0)
    return ""


def _split_oversized(line: str, chunk_size: int, keep_speaker: bool = False) -> list[str]:
    """Split one over-budget line into pieces that each fit `chunk_size`.

    With `keep_speaker`, the speaker label of the turn is repeated at the
    start of every piece (its tokens are taken out of the piece budget)."""
    label = _speaker_label(line) if keep_speaker else ""
    budget = chunk_size - _n_tokens(label)
    if budget < chunk_size // 2:  # degenerate budget: the label would eat the piece
        label, budget = "", chunk_size
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(line[len(label):]):
        sentence = sentence.strip()
        if not sentence:
            continue
        if _n_tokens(sentence) > budget:
            pieces.extend(_token_windows(sentence, budget))
        else:
            pieces.append(sentence)
    return [label + piece for piece in pieces]


def _units(text: str, chunk_size: int, speaker_turns: bool = False) -> list[tuple[str, int]]:
    units = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        n = _n_tokens(line)
        if n <= chunk_size:
            units.append((line, n))
        else:
            pieces = _split_oversized(line, chunk_size, keep_speaker=speaker_turns)
            units.extend((p, _n_tokens(p)) for p in pieces)
    return units


def extract_speakers(text: str) -> list[str]:
    speakers = set()
    for line in text.splitlines():
        line = line.strip()
        for pattern in _SPEAKER_PATTERNS:
            match = pattern.match(line)
            if match:
                speakers.add(match.group(1).strip())
                break
    return sorted(speakers)


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 60,
    detect_speakers: bool = False,
) -> list[Chunk]:
    if not text or not text.strip():
        return []

    units = _units(text, chunk_size, speaker_turns=detect_speakers)
    chunks: list[Chunk] = []
    current: list[tuple[str, int]] = []
    current_tokens = 0

    def flush():
        body = "\n".join(u for u, _ in current)
        chunks.append(
            Chunk(
                text=body,
                index=len(chunks),
                token_count=current_tokens,
                speakers=extract_speakers(body) if detect_speakers else [],
            )
        )

    for unit, n in units:
        if current and current_tokens + n > chunk_size:
            flush()
            # Carry trailing units as overlap, keeping room for the next unit.
            carried: list[tuple[str, int]] = []
            carried_tokens = 0
            for prev, pn in reversed(current):
                if carried_tokens + pn > chunk_overlap or carried_tokens + pn + n > chunk_size:
                    break
                carried.insert(0, (prev, pn))
                carried_tokens += pn
            current, current_tokens = carried, carried_tokens
        current.append((unit, n))
        current_tokens += n

    if current:
        flush()

    logger.info("Split text into %d chunks", len(chunks))
    return chunks


def chunk_transcript(transcript: str, chunk_size: int = 500, chunk_overlap: int = 60) -> list[Chunk]:
    """Chunk a speaker-attributed transcript (speakers detected per chunk)."""
    return chunk_text(transcript, chunk_size, chunk_overlap, detect_speakers=True)
