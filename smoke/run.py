"""Smoke test: conference accepted-paper lists + keyword filter + arXiv lookup. No LLM calls."""
import json, logging, sys, datetime as dt, collections
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from digest import fetch, rank

logging.basicConfig(level=logging.INFO)
cfg = yaml.safe_load(open("config.yaml"))
out = {"ran_at": dt.datetime.utcnow().isoformat(), "per_conference": {}}
allp = []
for conf in cfg["sources"]["conference_sites"]["conferences"]:
    for y in conf["years"]:
        c1 = {"sources": {"conference_sites": {"conferences": [{**conf, "years": [y]}]}}}
        key = f"{conf['name']} {y}"
        try:
            got = fetch.fetch_conference_sites(c1, None)
            m = rank.keyword_filter(got, cfg)
            out["per_conference"][key] = {"status": "ok" if got else "not published / empty", "n": len(got), "keyword_matched": len(m)}
            allp += m
        except Exception as e:
            out["per_conference"][key] = {"status": f"failed: {e}"[:200]}
matched = rank.dedupe(allp)
samples = collections.defaultdict(list)
for p in matched:
    rank.annotate(p, cfg)
    k = p["venue"].split(" (")[0]
    if len(samples[k]) < 4:
        samples[k].append({"title": p["title"], "venue": p["venue"], "tier": p["tier"], "bigtech": p["bigtech"],
                           "arxiv": fetch.openalex_find_arxiv_by_title(p["title"])})
out["samples"] = samples
Path("smoke/result.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1))
