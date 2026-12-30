"""Open-domain research engine for unspecific/unseen topics.

Searches local workspace/repo documents first (instant, offline), then optionally
queries public no-key reference APIs (Wikipedia REST summary + arXiv Atom feed).
Saves every cited brief to persistent JSON memory with explicit grounding tags.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional


DEFAULT_NOTES_PATH = Path("v149_data/research_notes.json")
_USER_AGENT = "JARVIS-V149-Research/1.0 (local research assistant)"
_STOP_WORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "on", "to", "for", "and", "or",
    "how", "why", "when", "where", "who", "does", "do", "can", "about", "explain", "tell", "me",
}


@dataclass
class ResearchFinding:
    title: str
    summary: str
    source: str
    grounding: str  # "local" | "wikipedia" | "arxiv"


@dataclass
class ResearchBrief:
    topic: str
    subqueries: list[str]
    findings: list[dict[str, str]]
    offline_only: bool
    timestamp: str
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_keywords(topic: str, max_terms: int = 6) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{1,}", topic.lower())
    seen: list[str] = []
    for tok in tokens:
        if tok in _STOP_WORDS or tok in seen:
            continue
        seen.append(tok)
        if len(seen) >= max_terms:
            break
    return seen


def plan_subqueries(topic: str) -> list[str]:
    """Break an unspecific prompt into focused research sub-queries."""
    clean = topic.strip().rstrip("?!. ")
    keys = extract_keywords(clean, max_terms=4)
    core = " ".join(keys) if keys else clean
    queries = [clean]
    if core.lower() != clean.lower():
        queries.append(core)
    if len(keys) >= 2:
        queries.append(f"{keys[0]} {keys[1]} principles")
    return queries[:3]


def search_local_docs(topic: str, root: Path | str = ".", max_results: int = 3) -> list[ResearchFinding]:
    """Search local Markdown/text files for grounded snippets matching the topic."""
    keywords = extract_keywords(topic)
    if not keywords:
        return []
    root_path = Path(root)
    scored: list[tuple[int, ResearchFinding]] = []
    for path in list(root_path.glob("*.md")) + list(root_path.glob("*.txt")):
        if not path.is_file() or path.stat().st_size > 200_000:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        low = text.lower()
        distinct_hits = sum(1 for kw in keywords if kw in low)
        # Skip boilerplate README.md unless topic matches strongly outside command examples
        if path.name.lower() == "readme.md" and distinct_hits < max(2, len(keywords)):
            continue
        score = sum(low.count(kw) for kw in keywords)
        if score <= 0:
            continue
        # Extract the highest-scoring paragraph
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 30]
        best_p = max(
            paragraphs,
            key=lambda p: sum(kw in p.lower() for kw in keywords),
            default=text[:280],
        )
        snippet = re.sub(r"\s+", " ", best_p)[:360]
        scored.append((
            score,
            ResearchFinding(
                title=path.name,
                summary=snippet,
                source=str(path),
                grounding="local",
            ),
        ))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [f for _, f in scored[:max_results]]


def _http_get(url: str, timeout: float = 6.0) -> Optional[str]:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None


def fetch_wikipedia_summary(topic: str, timeout: float = 6.0) -> Optional[ResearchFinding]:
    """Fetch a concise summary from Wikipedia's public REST API (no API key)."""
    slug = urllib.parse.quote(topic.strip().replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
    raw = _http_get(url, timeout=timeout)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    extract = (data.get("extract") or "").strip()
    if not extract:
        return None
    page_url = data.get("content_urls", {}).get("desktop", {}).get("page", url)
    return ResearchFinding(
        title=data.get("title", topic),
        summary=extract[:500],
        source=page_url,
        grounding="wikipedia",
    )


def fetch_arxiv_findings(topic: str, max_results: int = 2, timeout: float = 6.0) -> list[ResearchFinding]:
    """Search arXiv's public Atom API for recent papers on any scientific/technical topic."""
    q = urllib.parse.quote(f"all:{topic.strip()}")
    url = f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results={max_results}"
    raw = _http_get(url, timeout=timeout)
    if not raw:
        return []
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    findings: list[ResearchFinding] = []
    for entry in root.findall("a:entry", ns):
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", "", ns) or "")).strip()[:400]
        link = (entry.findtext("a:id", "", ns) or "").strip()
        if title and summary:
            findings.append(ResearchFinding(title=title, summary=summary, source=link, grounding="arxiv"))
    return findings


def save_brief(brief: ResearchBrief, notes_path: Path | str = DEFAULT_NOTES_PATH) -> None:
    path = Path(notes_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8")).get("notes", [])
        except Exception:
            existing = []
    existing.append(brief.to_dict())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": "149.0.0", "notes": existing}, indent=2), encoding="utf-8")
    tmp.replace(path)


def list_notes(query: str = "", notes_path: Path | str = DEFAULT_NOTES_PATH) -> list[dict[str, Any]]:
    path = Path(notes_path)
    if not path.is_file():
        return []
    notes = json.loads(path.read_text(encoding="utf-8")).get("notes", [])
    if not query.strip():
        return notes
    q = query.lower()
    return [n for n in notes if q in n.get("topic", "").lower() or q in json.dumps(n.get("findings", [])).lower()]


def conduct_research(
    topic: str,
    offline: bool = False,
    local_root: Path | str = ".",
    max_sources: int = 3,
    notes_path: Path | str = DEFAULT_NOTES_PATH,
    save: bool = True,
) -> ResearchBrief:
    """Run grounded research on any arbitrary/unspecific domain and persist the brief."""
    t0 = time.perf_counter()
    subqueries = plan_subqueries(topic)
    findings: list[ResearchFinding] = search_local_docs(topic, root=local_root, max_results=max_sources)

    if not offline and len(findings) < max_sources:
        wiki = fetch_wikipedia_summary(" ".join(extract_keywords(topic, 3)) or topic)
        if wiki:
            findings.append(wiki)
    if not offline and len(findings) < max_sources:
        needed = max(1, max_sources - len(findings))
        findings.extend(fetch_arxiv_findings(" ".join(extract_keywords(topic, 4)) or topic, max_results=needed))

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    brief = ResearchBrief(
        topic=topic,
        subqueries=subqueries,
        findings=[asdict(f) for f in findings[:max_sources]],
        offline_only=offline,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_ms=elapsed_ms,
    )
    if save:
        save_brief(brief, notes_path=notes_path)
    return brief
