"""
Granola Client — Pull meeting notes from Granola's official public API.

Requires a Business/Enterprise plan API key (Settings → Connectors → API keys),
passed via the GRANOLA_API_KEY env var (format: grn_...).

API reference: https://docs.granola.ai/introduction
  GET /v1/folders                      → list folders (cursor pagination)
  GET /v1/notes                        → list notes (folder_id, updated_after,
                                         created_after/before, cursor pagination)
  GET /v1/notes/{id}?include=transcript → full note: summary, attendees,
                                         calendar event, transcript segments

Notes:
- The API only returns notes that have a generated AI summary AND transcript.
- Rate limits: 25 req burst / 5 req/s sustained → we throttle + retry on 429.
- Read-only API; no webhooks yet. The sync lists the whole folder each run
  (cheap: 1 request / 30 notes) and diffs `updated_at` against local state,
  which also catches notes moved into the folder and retries failures.
"""

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dateutil.parser import parse as parse_date

from work_memory.core.config import get_settings
from work_memory.ingestion.models import MeetingNote

logger = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://public-api.granola.ai"
PAGE_SIZE = 30  # API maximum
REQUEST_INTERVAL_S = 0.25  # stay under the 5 req/s sustained rate
MAX_RETRIES = 3
MAX_TURN_CHARS = 700  # cap for merged same-speaker turns


class GranolaClient:
    """Client for Granola's official public API (read-only)."""

    def __init__(self, api_key: str | None = None, api_base: str | None = None):
        settings = get_settings().granola
        self.api_key = api_key or settings.api_key
        self.api_base = (api_base or settings.api_base).rstrip("/")
        if not self.api_key:
            raise ValueError(
                "GRANOLA_API_KEY is not set. Create an API key in the Granola "
                "desktop app (Settings → Connectors → API keys, Business/"
                "Enterprise plan required) and add it to your .env."
            )
        if not self.api_key.startswith("grn_"):
            logger.warning(
                "GRANOLA_API_KEY does not start with 'grn_' — is this really "
                "a Granola public API key?"
            )
        self._last_request_at = 0.0

    # ── HTTP plumbing ─────────────────────────────────────────────────────────

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

    def _get(self, client: httpx.Client, path: str, params: dict | None = None) -> dict:
        """GET with throttling and 429 retry."""
        url = f"{self.api_base}{path}"
        for attempt in range(MAX_RETRIES + 1):
            # Throttle to the sustained rate.
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < REQUEST_INTERVAL_S:
                time.sleep(REQUEST_INTERVAL_S - elapsed)
            self._last_request_at = time.monotonic()

            response = client.get(url, headers=self._headers(), params=params or {})
            if response.status_code == 429 and attempt < MAX_RETRIES:
                retry_after = float(response.headers.get("Retry-After", 2 ** attempt))
                logger.warning(
                    "Rate limited on %s; retrying in %.1fs (attempt %d/%d)",
                    path, retry_after, attempt + 1, MAX_RETRIES,
                )
                time.sleep(retry_after)
                continue
            if response.status_code == 401:
                raise RuntimeError(
                    "Granola API returned 401 Unauthorized. Check GRANOLA_API_KEY "
                    "(revoked? wrong workspace/account?)."
                )
            response.raise_for_status()
            return response.json()
        raise RuntimeError(f"Granola API: exhausted retries on {path}")

    def health_check(self) -> bool:
        """Cheap connectivity + auth check against the public API."""
        try:
            with httpx.Client(timeout=15) as client:
                self._get(client, "/v1/folders", {"page_size": 1})
            return True
        except (httpx.HTTPError, RuntimeError) as e:
            logger.error("Granola API health check failed: %s", e)
            return False

    # ── Folders ───────────────────────────────────────────────────────────────

    def get_folders(self) -> list[dict]:
        """List all accessible folders: [{id, name, parent_folder_id}, ...]."""
        folders: list[dict] = []
        with httpx.Client(timeout=30) as client:
            cursor: str | None = None
            while True:
                params: dict = {"page_size": PAGE_SIZE}
                if cursor:
                    params["cursor"] = cursor
                data = self._get(client, "/v1/folders", params)
                folders.extend(data.get("folders", []))
                if not data.get("hasMore"):
                    break
                cursor = data.get("cursor")
        logger.info("Found %d folders: %s", len(folders), [f.get("name") for f in folders])
        return folders

    def get_folder_by_name(self, folder_name: str) -> dict | None:
        """Find a folder by display name (case-insensitive)."""
        folders = self.get_folders()
        for folder in folders:
            if folder.get("name", "").lower() == folder_name.lower():
                return folder
        logger.warning(
            "Folder '%s' not found. Available: %s", folder_name, [f.get("name") for f in folders]
        )
        return None

    # ── Notes ─────────────────────────────────────────────────────────────────

    def resolve_folder(self, folder_name: str) -> dict:
        """Resolve a folder by name or raise.

        Guardrail: never fall back to an unfiltered listing, which would
        ingest every meeting of the account into the collection."""
        folder = self.get_folder_by_name(folder_name)
        if not folder:
            raise RuntimeError(
                f"GRANOLA_FOLDER='{folder_name}' could not be resolved. "
                "Aborting sync — fix the folder name, or unset GRANOLA_FOLDER "
                "to deliberately ingest all meetings."
            )
        logger.info("Folder '%s' resolved to %s", folder_name, folder["id"])
        return folder

    def list_notes(self, folder_id: str | None = None) -> list[dict]:
        """List note summaries {id, title, created_at, updated_at, deleted_at}
        with cursor pagination. Cheap: one request per 30 notes."""
        notes: list[dict] = []
        with httpx.Client(timeout=30) as client:
            cursor: str | None = None
            while True:
                params: dict = {"page_size": PAGE_SIZE}
                if folder_id:
                    params["folder_id"] = folder_id
                if cursor:
                    params["cursor"] = cursor
                data = self._get(client, "/v1/notes", params)
                notes.extend(data.get("notes", []))
                if not data.get("hasMore"):
                    break
                cursor = data.get("cursor")
        return notes

    def get_note(self, note_id: str) -> MeetingNote:
        """Fetch one note with its transcript, normalized for ingestion."""
        with httpx.Client(timeout=60) as client:
            note = self._get(client, f"/v1/notes/{note_id}", {"include": "transcript"})
        return self._normalize_note(note)

    # ── Normalization ─────────────────────────────────────────────────────────

    def _normalize_note(self, note: dict) -> MeetingNote:
        """Turn a public-API note into a `MeetingNote`."""
        notes_parts = []
        summary_md = note.get("summary_markdown") or note.get("summary_text") or ""
        if summary_md.strip():
            notes_parts.append(summary_md.strip())
        private_md = note.get("private_notes_markdown") or note.get("private_notes_text") or ""
        if private_md.strip():
            notes_parts.append("## My notes\n\n" + private_md.strip())

        return MeetingNote(
            id=note.get("id", ""),
            title=(note.get("title") or "").strip() or "Untitled Meeting",
            date=_event_start(note) or note.get("created_at", ""),
            updated_at=note.get("updated_at", ""),
            deleted_at=note.get("deleted_at"),
            web_url=note.get("web_url", ""),
            owner=(note.get("owner") or {}).get("name", ""),
            attendees=self._extract_attendees(note),
            notes="\n\n".join(notes_parts),
            transcript=self._format_transcript(note.get("transcript")),
        )

    def _extract_attendees(self, note: dict) -> list[str]:
        """Attendees from note metadata, falling back to calendar invitees."""
        attendees: list[str] = []
        seen: set[str] = set()

        for person in note.get("attendees") or []:
            label = person.get("name") or person.get("email") or ""
            if label and label.casefold() not in seen:
                seen.add(label.casefold())
                attendees.append(label)

        if not attendees:
            event = note.get("calendar_event") or {}
            for invitee in event.get("invitees") or []:
                email = invitee.get("email", "")
                if email and email.casefold() not in seen:
                    seen.add(email.casefold())
                    attendees.append(email)

        return attendees

    def _format_transcript(self, segments) -> str:
        """
        Render transcript segments as one line per speaker turn:

            Me: [00:00] I'm done pretending...
            Them: [00:12] Finally...

        Consecutive segments from the same speaker are merged into a turn
        (capped at MAX_TURN_CHARS so in-person meetings recorded on a single
        microphone still produce reasonably sized lines). Speaker label:
        diarization_label ("Speaker A", iOS) when present, else source mapped
        to Me (microphone) / Them (speaker). Timestamps are offsets from the
        first segment.
        """
        if not isinstance(segments, list) or not segments:
            return ""

        base_ts = _parse_ts(segments[0].get("start_time"))
        turns: list[list] = []  # [speaker, stamp, [texts], chars]
        for seg in segments:
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            speaker_info = seg.get("speaker") or {}
            speaker = speaker_info.get("diarization_label")
            if not speaker:
                source = speaker_info.get("source", "")
                speaker = {"microphone": "Me", "speaker": "Them"}.get(source, source)

            last = turns[-1] if turns else None
            if last and last[0] == speaker and last[3] + len(text) <= MAX_TURN_CHARS:
                last[2].append(text)
                last[3] += len(text) + 1
                continue

            stamp = ""
            seg_ts = _parse_ts(seg.get("start_time"))
            if base_ts and seg_ts:
                stamp = _fmt_offset((seg_ts - base_ts).total_seconds())
            turns.append([speaker, stamp, [text], len(text)])

        lines = []
        for speaker, stamp, texts, _ in turns:
            prefix = f"{speaker}: " if speaker else ""
            stamp_txt = f"[{stamp}] " if stamp else ""
            lines.append(f"{prefix}{stamp_txt}{' '.join(texts)}")

        transcript = "\n".join(lines)
        logger.info(
            "Formatted transcript: %d segments → %d turns, %d chars",
            len(segments), len(lines), len(transcript),
        )
        return transcript


# ── Helpers ───────────────────────────────────────────────────────────────────


def _event_start(note: dict) -> str:
    """Calendar event start time when the note is linked to an event."""
    event = note.get("calendar_event") or {}
    for key in ("start_time", "scheduled_start_time", "start"):
        value = event.get(key)
        if isinstance(value, dict):
            value = value.get("dateTime") or value.get("date")
        if isinstance(value, str) and value:
            return value
    return ""


def _parse_ts(value) -> datetime | None:
    if not value:
        return None
    try:
        return parse_date(value)
    except (ValueError, OverflowError, TypeError):
        return None


def _fmt_offset(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def load_transcript_file(path: str) -> MeetingNote:
    """
    Load a transcript from a local file (for manual ingestion).

    Supports .txt, .md (the whole file is the transcript) and .json
    ({id, title, date, attendees, notes, transcript}).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Transcript file not found: {path}")

    text = file_path.read_text(encoding="utf-8")
    mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=UTC).isoformat()

    if file_path.suffix == ".json":
        data = json.loads(text)
        return MeetingNote(
            id=data.get("id", file_path.stem),
            title=data.get("title", file_path.stem),
            date=data.get("date") or data.get("created_at") or mtime,
            updated_at=data.get("updated_at", mtime),
            attendees=data.get("attendees", []),
            notes=data.get("notes") or data.get("content", ""),
            transcript=data.get("transcript", text),
        )

    return MeetingNote(
        id=file_path.stem,
        title=file_path.stem.replace("-", " ").replace("_", " ").title(),
        date=mtime,
        updated_at=mtime,
        transcript=text,
    )
