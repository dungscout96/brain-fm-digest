"""Deterministic filtering, dedup, venue tiering, big-tech detection, verdicts and sorting."""
from __future__ import annotations

import re

TIER_ORDER = {"T1": 0, "T2": 1, "T3": 2, "P": 3}
NOT_ACCEPTED = re.compile(r"under review|submitted to|in submission|under submission|preprint", re.I)
NEURIPS26 = re.compile(r"(neurips|nips|neural information processing).{0,40}2026|2026.{0,20}(neurips|nips)", re.I)


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())[:120]


def _kw_regex(terms):
    """Acronyms (>=2 capitals, e.g. EEG, MEG, fMRI, BCI) match case-sensitively as whole words (plural ok),
    so 'MEG' doesn't hit 'MegAD'. Other terms match case-insensitively as word prefixes (pretrain -> pretraining)."""
    acr, words = [], []
    for t in terms:
        (acr if sum(ch.isupper() for ch in t) >= 2 else words).append(t)
    sep = lambda t: re.escape(t).replace(r"\ ", r"[\s-]?").replace(r"\-", r"[\s-]?")  # noqa: E731
    pats = []
    if acr:
        pats.append(r"(?<![A-Za-z0-9])(?:" + "|".join(sep(t) for t in acr) + r")s?(?![A-Za-z0-9])")
    if words:
        pats.append(r"(?i:(?<![A-Za-z])(?:" + "|".join(sep(t) for t in words) + r"))")
    return re.compile("|".join(pats))


def keyword_filter(papers: list[dict], cfg: dict) -> list[dict]:
    mod = _kw_regex(cfg["keywords"]["modality"])
    met = _kw_regex(cfg["keywords"]["method"])
    keep = []
    for p in papers:
        text = f"{p['title']} {p['abstract']}"
        if mod.search(text) and met.search(text):
            keep.append(p)
    return keep


def dedupe(papers: list[dict]) -> list[dict]:
    """Merge records of the same paper (e.g. arXiv + OpenAlex published version)."""
    by_key: dict[str, dict] = {}
    for p in papers:
        k = norm_title(p["title"])
        if not k:
            continue
        if k not in by_key:
            by_key[k] = p
            continue
        a = by_key[k]
        # merge: keep arXiv links (best for NotebookLM), the published venue, union of affiliations
        merged = dict(a)
        for field in ("abstract", "code_url", "fulltext_url", "url_pdf"):
            if not merged.get(field) and p.get(field):
                merged[field] = p[field]
        if p.get("venue") and not merged.get("venue"):
            merged["venue"] = p["venue"]
        merged["venue_text"] = " | ".join(x for x in {a.get("venue_text", ""), p.get("venue_text", "")} if x)
        merged["affiliations"] = sorted(set(a.get("affiliations") or []) | set(p.get("affiliations") or []))
        if p["id"].startswith("arxiv:") and not a["id"].startswith("arxiv:"):
            for f in ("id", "url_notebook", "arxiv_id"):
                if p.get(f):
                    merged[f] = p[f]
        merged["also_ids"] = sorted(set(a.get("also_ids", []) + [a["id"], p["id"]]) - {merged["id"]})
        by_key[k] = merged
    return list(by_key.values())


def tier_for(p: dict, cfg: dict) -> str:
    venue = (p.get("venue") or "").strip()
    texts = []
    if venue:
        texts.append(venue)
    for chunk in re.split(r"\s*\|\s*", p.get("venue_text") or ""):
        if chunk and chunk != venue and not NOT_ACCEPTED.search(chunk):
            texts.append(chunk)
    if not texts:
        return "P"
    joined = " | ".join(texts)
    if re.search(r"workshop", joined, re.I):
        return "T3"
    for tier in ("T1", "T2", "T3"):
        for rx in cfg["tiers"][tier]:
            for t in texts:
                if re.search(rx, t, re.I):
                    return tier
    return "T3" if venue else "P"  # unknown named venue -> T3; free-text comment with no venue -> preprint


def bigtech_for(p: dict, cfg: dict) -> list[str]:
    hits = set(p.get("bigtech_llm") or [])
    for org, rx in cfg["bigtech"].items():
        for aff in p.get("affiliations") or []:
            if re.search(rx, aff, re.I):
                hits.add(org)
    # normalise LLM-reported names onto config keys
    norm = set()
    for h in hits:
        for org, rx in cfg["bigtech"].items():
            if h == org or re.search(rx, h, re.I):
                norm.add(org)
    return sorted(norm)


def annotate(p: dict, cfg: dict) -> dict:
    p["tier"] = tier_for(p, cfg)
    p["bigtech"] = bigtech_for(p, cfg)
    p["neurips26"] = bool(NEURIPS26.search(f"{p.get('venue','')} {p.get('venue_text','')}"))
    p["rank_tier"] = "T1" if p["bigtech"] else p["tier"]
    return p


def verdict(p: dict, cfg: dict) -> str:
    v = cfg["verdict"]
    n, r = p.get("novelty"), p.get("rigor")
    if n is None or r is None:
        return "UNREVIEWED"
    s = n + r
    if s >= v["must_read_min_score"] or (p.get("bigtech") and r >= v["bigtech_must_read_min_rigor"]):
        return "MUST-READ"
    if s <= v["skip_max_score"] or p.get("llm_verdict") == "SKIP":
        return "SKIP"
    return "SKIM"


def sort_key(p: dict):
    score = (p.get("novelty") or 0) + (p.get("rigor") or 0)
    return (TIER_ORDER[p["rank_tier"]], -score, -_datenum(p))


def pre_assess_key(p: dict):
    """Order for spending the full-text budget: big tech / top venues first, then newest."""
    return (TIER_ORDER[p["rank_tier"]], -_datenum(p))


def _datenum(p: dict) -> int:
    d = re.sub(r"\D", "", p.get("published") or "")
    return int(d) if d else 0
