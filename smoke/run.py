"""Smoke test: NeurIPS 2026 source + keyword filter + arXiv lookup. No LLM calls, no state changes."""
import json, logging, sys, datetime as dt
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from digest import fetch, rank

logging.basicConfig(level=logging.INFO)
cfg = yaml.safe_load(open("config.yaml"))
out = {"ran_at": dt.datetime.utcnow().isoformat()}

def probe(name, fn):
    try:
        got = fn(cfg, dt.date.today() - dt.timedelta(days=3))
        out[name] = {"status": "ok", "n": len(got)}
        return got
    except Exception as e:
        out[name] = {"status": f"failed: {e}"[:300]}
        return []

nips = probe("neurips_site", fetch.fetch_neurips_site)
orv = probe("openreview", fetch.fetch_openreview)
rss = probe("arxiv_rss", fetch.fetch_arxiv_rss)
api = probe("arxiv_api", fetch.fetch_arxiv)

matched = rank.dedupe(rank.keyword_filter(nips + orv, cfg))
out["neurips_keyword_matched"] = len(matched)
out["brain_of_found"] = any("Brain-OF" in p["title"] for p in matched)
sample = sorted(matched, key=lambda p: ("Brain-OF" not in p["title"], p["title"]))[:12]
rows = []
for p in sample:
    rank.annotate(p, cfg)
    aid = fetch.openalex_find_arxiv_by_title(p["title"])
    rows.append({"title": p["title"], "venue": p["venue"], "tier": p["tier"], "neurips26": p["neurips26"],
                 "bigtech": p["bigtech"], "arxiv": aid, "url": p["url_abs"]})
out["sample"] = rows
out["all_matched_titles"] = [p["title"] for p in matched]
Path("smoke/result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k != "all_matched_titles"}, indent=1))
