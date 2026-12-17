"""
Live News & Fact-Check Corroboration Engine (Through Present Year 2026)
Author: Aj

Combines the trained ML stylistic classifier with real-time Google News RSS
corroboration so news claims up to the current year (2026) can be verified
against dated reporting and surfaced as REAL, FAKE, or UNVERIFIED.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

import requests
from nltk.corpus import stopwords

GNEWS_RSS_URL = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

CREDIBLE_SOURCES = {
    "reuters",
    "associated press",
    "ap news",
    "bbc",
    "bbc news",
    "npr",
    "the new york times",
    "new york times",
    "the washington post",
    "washington post",
    "wall street journal",
    "the wall street journal",
    "financial times",
    "bloomberg",
    "cbs news",
    "nbc news",
    "abc news",
    "cnn",
    "pbs",
    "the guardian",
    "cnbc",
    "politico",
    "axios",
    "al jazeera",
    "esa",
    "nasa",
    "nature",
    "science",
    "who",
    "cdc",
    "forbes",
    "time",
    "the economist",
    "usa today",
    "los angeles times",
    "snopes",
    "politifact",
    "factcheck.org",
    "full fact",
}

DEBUNK_MARKERS = (
    "fact check",
    "fact-check",
    "hoax",
    "debunk",
    "false claim",
    "falsely claims",
    "fake news",
    "fabricated",
    "satire",
    "misleading",
    "no evidence",
    "not true",
    "rumor",
)

STOPWORDS_EXTRA = {
    "breaking",
    "shocking",
    "truth",
    "exposed",
    "share",
    "delete",
    "anonymous",
    "insider",
    "reveals",
    "report",
    "reports",
    "reported",
    "officials",
    "sources",
    "said",
    "says",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "today",
    "yesterday",
    "next",
    "week",
    "confirmed",
}


def extract_query_terms(text: str, title: str = "", max_terms: int = 8) -> tuple[str, list[str]]:
    """Extract salient keywords and entities from title/text for live news search."""
    try:
        sw = set(stopwords.words("english"))
    except LookupError:
        sw = set()
    sw = sw | STOPWORDS_EXTRA

    focus = title.strip() if len(title.strip().split()) >= 4 else text[:320]
    raw_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}", focus)

    salient: list[str] = []
    seen: set[str] = set()

    # Prioritize capitalized entities and 4-digit years first
    for tok in raw_tokens:
        low = tok.lower().strip("'")
        if low in sw or len(low) < 3 or low in seen:
            continue
        if tok[0].isupper() or re.fullmatch(r"20\d{2}", tok):
            seen.add(low)
            salient.append(low)

    for tok in raw_tokens:
        low = tok.lower().strip("'")
        if low in sw or len(low) < 3 or low in seen:
            continue
        seen.add(low)
        salient.append(low)

    selected = salient[:max_terms]
    query = " ".join(selected) if selected else focus[:120]
    return query, selected


def _tokenize_headline(headline: str) -> set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", headline)}


def fetch_live_news_evidence(text: str, title: str = "", timeout_s: float = 6.0) -> dict[str, Any]:
    """Query Google News RSS up to the present year and score corroboration/debunking."""
    query, query_terms = extract_query_terms(text, title=title)
    current_year = datetime.now().year
    if not query.strip():
        return {
            "live_status": "skipped",
            "query": "",
            "present_year": current_year,
            "corroborating_count": 0,
            "credible_corroborating_count": 0,
            "debunk_count": 0,
            "articles": [],
        }

    url = GNEWS_RSS_URL.format(query=quote_plus(query))
    try:
        resp = requests.get(
            url,
            timeout=timeout_s,
            headers={"User-Agent": "Mozilla/5.0 (VeritasDesk/1.0)"},
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
    except Exception as exc:
        return {
            "live_status": "unavailable",
            "error": str(exc),
            "query": query,
            "present_year": current_year,
            "corroborating_count": 0,
            "credible_corroborating_count": 0,
            "debunk_count": 0,
            "articles": [],
        }

    q_set = set(query_terms)
    min_overlap = 2 if len(q_set) <= 4 else 3

    corroborating = 0
    credible_corroborating = 0
    debunk_hits = 0
    scored_articles: list[dict[str, Any]] = []

    for item in root.findall(".//item")[:25]:
        art_title = (item.findtext("title") or "").strip()
        art_link = (item.findtext("link") or "").strip()
        art_pub = (item.findtext("pubDate") or "").strip()
        art_source = (item.findtext("source") or "News Source").strip()

        h_tokens = _tokenize_headline(art_title)
        matched_terms = sorted(q_set & h_tokens)
        overlap_count = len(matched_terms)
        overlap_ratio = overlap_count / max(1, min(len(q_set), 6))

        low_title = art_title.lower()
        is_debunk = any(marker in low_title for marker in DEBUNK_MARKERS) and overlap_count >= 2
        is_credible = art_source.lower() in CREDIBLE_SOURCES or any(
            cs in art_source.lower() for cs in ("reuters", "associated press", "bbc", "times", "post", "journal", "npr", "esa", "nasa", "cbs", "nbc", "abc")
        )
        is_corroborating = (overlap_count >= min_overlap or overlap_ratio >= 0.45) and not is_debunk

        if is_debunk:
            debunk_hits += 1
        elif is_corroborating:
            corroborating += 1
            if is_credible:
                credible_corroborating += 1

        if overlap_count >= 2 or is_debunk:
            scored_articles.append(
                {
                    "title": art_title,
                    "source": art_source,
                    "pub_date": art_pub,
                    "link": art_link,
                    "is_credible": is_credible,
                    "is_debunk": is_debunk,
                    "is_corroborating": is_corroborating,
                    "overlap_count": overlap_count,
                    "matched_terms": matched_terms,
                }
            )

    scored_articles.sort(
        key=lambda a: (a["is_debunk"], a["is_credible"], a["overlap_count"]),
        reverse=True,
    )

    return {
        "live_status": "ok",
        "query": query,
        "present_year": current_year,
        "corroborating_count": corroborating,
        "credible_corroborating_count": credible_corroborating,
        "debunk_count": debunk_hits,
        "articles": scored_articles[:6],
    }


def fuse_verdict(
    ml_prob_real: float,
    ml_prob_fake: float,
    word_count: int,
    live_evidence: dict[str, Any],
) -> dict[str, Any]:
    """
    Combine ML linguistic score and live news corroboration into a 3-way verdict:
    REAL, FAKE, or UNCERTAIN (neither confirmed nor debunked).
    """
    ml_label = "FAKE" if ml_prob_fake >= 0.5 else "REAL"
    status = live_evidence.get("live_status", "unavailable")
    cred = live_evidence.get("credible_corroborating_count", 0)
    corr = live_evidence.get("corroborating_count", 0)
    debunk = live_evidence.get("debunk_count", 0)

    if status != "ok":
        if max(ml_prob_real, ml_prob_fake) < 0.65 or word_count < 15:
            return {
                "final_label": "UNCERTAIN",
                "verdict_reason": "Live news verification unavailable and ML confidence/length is insufficient for a definitive verdict.",
            }
        return {
            "final_label": ml_label,
            "verdict_reason": "Live news unavailable; verdict reflects trained ML linguistic model only.",
        }

    if debunk >= 1 and cred == 0:
        return {
            "final_label": "FAKE",
            "verdict_reason": f"Live search found {debunk} debunk/fact-check warning(s) with no credible news corroboration.",
        }

    if cred >= 2 or (cred >= 1 and corr >= 2 and ml_prob_fake < 0.90):
        return {
            "final_label": "REAL",
            "verdict_reason": f"Corroborated by {cred} credible news outlet(s) ({corr} total matching reports up to {live_evidence['present_year']}).",
        }

    if ml_prob_fake >= 0.75 and cred == 0 and corr == 0:
        return {
            "final_label": "FAKE",
            "verdict_reason": f"Strong misinformation linguistic markers (ML FAKE {ml_prob_fake*100:.1f}%) with zero corroborating news coverage up to {live_evidence['present_year']}.",
        }

    if ml_prob_real >= 0.75 and corr >= 1 and debunk == 0:
        return {
            "final_label": "REAL",
            "verdict_reason": f"Consistent editorial style (ML REAL {ml_prob_real*100:.1f}%) with {corr} matching news report(s).",
        }

    return {
        "final_label": "UNCERTAIN",
        "verdict_reason": (
            f"Neither strongly confirmed nor debunked by live coverage up to {live_evidence['present_year']} "
            f"(credible matches: {cred}, total matches: {corr}; ML REAL {ml_prob_real*100:.1f}% / FAKE {ml_prob_fake*100:.1f}%)."
        ),
    }
