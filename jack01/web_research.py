"""Track 5 (T047, T049, T050): General web lookup, cross-verification & citation fidelity."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any, Optional


_UA = "JARVIS-Jack01/1.0"


def fetch_duckduckgo_instant(query: str, timeout: float = 6.0) -> Optional[dict[str, str]]:
    """T047: Zero-key DuckDuckGo Instant Answer JSON lookup."""
    q = urllib.parse.quote(query.strip())
    url = f"https://api.duckduckgo.com/?q={q}&format=json&no_html=1&skip_disambig=1"
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None
    abstract = (data.get("AbstractText") or "").strip()
    if not abstract:
        return None
    return {
        "title": data.get("Heading") or query,
        "summary": abstract[:500],
        "source": data.get("AbstractURL") or url,
        "grounding": "duckduckgo",
    }


def check_citation_fidelity(synthesis: str, findings: list[dict[str, str]]) -> dict[str, Any]:
    """T050: Measure what fraction of content words in `synthesis` are grounded in `findings`."""
    src_text = " ".join(f"{f.get('title', '')} {f.get('summary', '')}" for f in findings).lower()
    src_words = set(re.findall(r"[a-zA-Z0-9]{4,}", src_text))
    syn_words = [w for w in re.findall(r"[a-zA-Z0-9]{4,}", synthesis.lower())]
    if not syn_words:
        return {"grounded_ratio": 0.0, "total_terms": 0, "ungrounded_terms": []}
    ungrounded = sorted({w for w in syn_words if w not in src_words})
    grounded_count = sum(1 for w in syn_words if w in src_words)
    return {
        "grounded_ratio": round(grounded_count / len(syn_words), 4),
        "total_terms": len(syn_words),
        "ungrounded_terms": ungrounded[:15],
    }


def cross_verify_findings(findings: list[dict[str, str]]) -> dict[str, Any]:
    """T049: Measure keyword overlap agreement across independent retrieved sources."""
    if len(findings) < 2:
        return {"sources": len(findings), "multi_source_agreement": False, "shared_terms": []}
    term_sets = [set(re.findall(r"[a-zA-Z]{5,}", f.get("summary", "").lower())) for f in findings]
    counts: dict[str, int] = {}
    for ts in term_sets:
        for w in ts:
            counts[w] = counts.get(w, 0) + 1
    shared = sorted([w for w, c in counts.items() if c >= 2])
    return {
        "sources": len(findings),
        "multi_source_agreement": len(shared) >= 2,
        "shared_terms": shared[:12],
    }
