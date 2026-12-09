"""
HTML export parser — Confluence and Notion pages → `Page`.

Both tools export a folder of static HTML files. Parsing is the same for
both; an `ExportFormat` holds what differs (the wrappers to strip, the title
suffix, whether generated index pages are skipped).

The name of the export folder is the page's *space*: an export is one
Confluence space or one Notion workspace, and a flat Confluence export has
nothing else that says where a page comes from. A search can be scoped to it.

A page id is a hash of the export folder *name* and of the page path inside
it: stable across runs and machines, and distinct for two exports that both
contain e.g. `index.html`. A page that moves inside the export is a new page.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from work_memory.ingestion.models import Page


@dataclass(frozen=True)
class ExportFormat:
    name: str
    noise_tags: tuple[str, ...]
    noise_selectors: tuple[str, ...]
    # Removed from the end of <title> ("Roadmap | Notion" → "Roadmap").
    title_suffix: re.Pattern[str] | None = None
    # The export contains generated index / table-of-contents pages.
    skip_index_pages: bool = False


CONFLUENCE_EXPORT = ExportFormat(
    name="Confluence",
    noise_tags=("script", "style", "noscript", "nav", "header", "footer"),
    noise_selectors=(
        "#header", "#footer", ".aui-header", ".aui-sidebar", ".page-metadata", ".breadcrumbs",
    ),
)

NOTION_EXPORT = ExportFormat(
    name="Notion",
    noise_tags=("script", "style", "noscript", "svg", "nav", "header", "footer"),
    noise_selectors=(
        ".notion-header", ".notion-topbar", ".notion-scroller", ".notion-column-list",
        ".breadcrumbs",
    ),
    title_suffix=re.compile(r"\s*\|\s*Notion\s*$"),
    skip_index_pages=True,
)


def page_id(export_name: str, relative_path: str) -> str:
    return hashlib.sha1(f"{export_name}/{relative_path}".encode()).hexdigest()


def flatten_tables_inplace(soup: BeautifulSoup) -> None:
    """Replace each <table> with one text line per row ("a | b | c").

    Without this, get_text(separator="\\n") puts every cell on its own line
    and row structure is lost.
    """
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                rows.append(" | ".join(cells))
        block = soup.new_tag("div")
        block.string = "\n".join(rows)
        table.replace_with(block)


def _headings(soup: BeautifulSoup) -> list[str]:
    return [
        text
        for tag in soup.find_all(["h1", "h2", "h3"])
        if (text := tag.get_text(" ", strip=True))
    ]


def _title(soup: BeautifulSoup, path: Path, fmt: ExportFormat) -> str:
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
        if fmt.title_suffix:
            title = fmt.title_suffix.sub("", title)
        if title:
            return title
    h1 = soup.find("h1")
    if h1 and (text := h1.get_text(" ", strip=True)):
        return text
    return path.stem.replace("-", " ").replace("_", " ").strip() or "Untitled"


def _is_index_page(soup: BeautifulSoup, relative_path: str) -> bool:
    if relative_path.lower().endswith(("index.html", "toc.html")):
        return True
    text = soup.get_text(" ", strip=True).lower()
    return "table of contents" in text and len(text) < 4000


def _text(soup: BeautifulSoup, fmt: ExportFormat) -> str:
    for tag in soup(list(fmt.noise_tags)):
        tag.decompose()
    for selector in fmt.noise_selectors:
        for tag in soup.select(selector):
            tag.decompose()
    flatten_tables_inplace(soup)
    body = soup.body or soup
    text = body.get_text(separator="\n", strip=True)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def load_page(path: str | Path, root: str | Path, fmt: ExportFormat) -> Page | None:
    """Parse one exported HTML file. `root` is the export folder the file
    belongs to. Returns None for a generated index page."""
    path, root = Path(path).resolve(), Path(root).resolve()
    relative_path = path.relative_to(root).as_posix()

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    if fmt.skip_index_pages and _is_index_page(soup, relative_path):
        return None

    # Title and headings are read before the page furniture is stripped.
    title = _title(soup, path, fmt)
    headings = _headings(soup)
    parent = Path(relative_path).parent.as_posix()
    return Page(
        id=page_id(root.name, relative_path),
        title=title,
        content=_text(soup, fmt),
        space=root.name,
        source_path=relative_path,
        parent_path="" if parent == "." else parent,
        headings=headings,
        updated_at=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
    )


def load_export(folder: str | Path, fmt: ExportFormat, max_files: int | None = None) -> list[Page]:
    """Parse every HTML page under an export folder (sorted by path)."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"{fmt.name} export folder not found: {folder}")
    pages: list[Page] = []
    for path in sorted(root.rglob("*.html")):
        page = load_page(path, root, fmt)
        if page is not None:
            pages.append(page)
        if max_files is not None and len(pages) >= max_files:
            break
    return pages
