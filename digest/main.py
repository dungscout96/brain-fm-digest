"""Run the daily pipeline: fetch -> filter -> screen (LLM) -> enrich -> assess (LLM) -> rank -> write report data."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
from pathlib import Path

import yaml

from . import fetch, llm, rank

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "data"
STATE = ROOT / "state" / "seen.json"
log = logging.getLogger("digest")

KEEP_FIELDS = [
    "id", "also_ids", "source", "title", "authors", "affiliations", "published", "venue", "tier", "rank_tier",
    "bigtech", "neurips26", "theme", "secondary_theme", "modality", "novelty", "rigor", "verdict",
    "whats_new", "strength", "weakness", "read_level", "url_abs", "url_pdf", "url_notebook", "code_url",
]


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def run(lookback: int | None, dry_run: bool = False, limit_assess: int | None = None) -> Path:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    today = dt.date.today()
    lookback = lookback or cfg["lookback_days"]
    cutoff = today - dt.timedelta(days=lookback)
    seen: dict = load_json(STATE, {})

    raw, status = fetch.fetch_all(cfg, cutoff)
    cands = rank.dedupe(rank.keyword_filter(raw, cfg))
    new = [p for p in cands if p["id"] not in seen and not any(x in seen for x in p.get("also_ids", []))]
    log.info("fetched=%d keyword-matched=%d new=%d", len(raw), len(cands), len(new))

    if dry_run:
        for p in new:
            p.update(theme="Other", modality="", whats_new="(dry run — no LLM)")
        relevant = new
    else:
        relevant = llm.screen(new, cfg)

    mailto = cfg["sources"]["openalex"].get("mailto", "")
    for p in relevant:
        if not p["id"].startswith("arxiv:") and not p.get("arxiv_id") and p["source"] in {c["host"] for c in cfg["sources"]["conference_sites"]["conferences"]}:
            aid = fetch.openalex_find_arxiv_by_title(p["title"], mailto)
            if aid:  # prefer arXiv for full text and NotebookLM
                p.update(arxiv_id=aid, url_notebook=f"https://arxiv.org/abs/{aid}",
                         fulltext_url=f"https://arxiv.org/html/{aid}", url_pdf=f"https://arxiv.org/pdf/{aid}")
        if p["id"].startswith("arxiv:") and not p.get("affiliations"):
            oa = fetch.openalex_lookup_arxiv(p["id"].split(":", 1)[1], mailto)
            if oa:
                p["affiliations"] = oa["affiliations"]
                if oa.get("venue") and not p.get("venue"):
                    p["venue"] = oa["venue"]
        rank.annotate(p, cfg)

    budget = cfg["max_assess_per_run"] if limit_assess is None else limit_assess
    for i, p in enumerate(sorted(relevant, key=rank.pre_assess_key)):
        if dry_run or i >= budget:
            continue
        try:
            llm.assess(p, cfg)
        except Exception:  # noqa: BLE001
            log.exception("assess failed: %s", p["title"])
        rank.annotate(p, cfg)  # LLM may have found big-tech affiliations / venue claims
    for p in relevant:
        p["verdict"] = rank.verdict(p, cfg)

    relevant.sort(key=rank.sort_key)
    report = {
        "date": today.isoformat(),
        "window": {"from": cutoff.isoformat(), "to": today.isoformat(), "days": lookback},
        "sources": status,
        "counts": {
            "candidates": len(new), "relevant": len(relevant),
            "by_tier": {t: sum(p["rank_tier"] == t for p in relevant) for t in rank.TIER_ORDER},
            "must_read": sum(p["verdict"] == "MUST-READ" for p in relevant),
        },
        "themes": cfg["themes"],
        "papers": [{k: p.get(k) for k in KEEP_FIELDS} for p in relevant],
    }

    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{today.isoformat()}.json"
    if out.exists():  # second run on the same day: merge, newest assessment wins
        prev = load_json(out, {})
        ids = {p["id"] for p in report["papers"]}
        report["papers"] += [p for p in prev.get("papers", []) if p["id"] not in ids]
        report["papers"].sort(key=rank.sort_key)
        report["counts"]["relevant"] = len(report["papers"])
        report["counts"]["must_read"] = sum(p["verdict"] == "MUST-READ" for p in report["papers"])
        report["counts"]["by_tier"] = {t: sum(p["rank_tier"] == t for p in report["papers"]) for t in rank.TIER_ORDER}
    if not dry_run:
        try:
            report["summary"] = llm.summarize(report["papers"], cfg)
        except Exception:  # noqa: BLE001
            log.exception("summary failed")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))

    index = load_json(DATA / "index.json", [])
    index = [e for e in index if e["date"] != today.isoformat()]
    index.insert(0, {"date": today.isoformat(), "relevant": report["counts"]["relevant"],
                     "must_read": report["counts"]["must_read"]})
    (DATA / "index.json").write_text(json.dumps(index, indent=1))

    if not dry_run:  # only remember papers once they've actually been screened
        for p in new:
            seen[p["id"]] = today.isoformat()
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(seen, indent=0, sort_keys=True))
    log.info("wrote %s (%d papers, %d must-read)", out, report["counts"]["relevant"], report["counts"]["must_read"])
    return out


def resummarize(date: str) -> None:
    """Regenerate only the briefing for an existing digest (no fetching, no re-scoring)."""
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    path = DATA / f"{date}.json"
    report = load_json(path, None)
    if report is None:
        raise SystemExit(f"no digest for {date}")
    report["summary"] = llm.summarize(report["papers"], cfg)
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    log.info("re-summarized %s", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=int, default=None, help="days to look back (default: config)")
    ap.add_argument("--dry-run", action="store_true", help="skip LLM calls and don't update seen state")
    ap.add_argument("--limit-assess", type=int, default=None, help="override full-text budget")
    ap.add_argument("--resummarize", metavar="YYYY-MM-DD", help="only regenerate the briefing for that digest")
    a = ap.parse_args()
    logging.basicConfig(level=os.environ.get("LOGLEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.resummarize:
        resummarize(a.resummarize)
    else:
        run(a.lookback, a.dry_run, a.limit_assess)


if __name__ == "__main__":
    main()
