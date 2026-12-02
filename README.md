# Brain FM Paper Digest

A daily, ranked and critically screened digest of new papers on **brain / neural-data foundation models**
(EEG, MEG, iEEG/ECoG, fMRI, fNIRS, spikes), published to GitHub Pages.

**Report:** https://dungscout96.github.io/brain-fm-digest/

## How it works

| Step | How |
|---|---|
| Fetch | neurips.cc accepted-papers list (NeurIPS 2026 backlog, all dates), arXiv RSS (latest announcement) + arXiv API, bioRxiv/medRxiv API, OpenAlex (published journals/conferences), OpenReview (accepted NeurIPS 2026 papers) |
| Prefilter | keyword match (modality AND method terms) — no model |
| Dedup + memory | title-normalised merge across sources; `state/seen.json` so nothing repeats |
| Screen | cheap model (Haiku) on abstracts → relevant? theme, modality |
| Enrich | OpenAlex affiliations + venue; venue tier (T1/T2/T3/P) and ★BigTech boost from `config.yaml` |
| Assess | stronger model (Sonnet) reads full text (arXiv HTML → PDF → abstract) → novelty 1–5, rigor 1–5, strength, red flag |
| Rank | ★BigTech/T1 → T2 → T3 → preprint, then novelty+rigor; verdict MUST-READ / SKIM / SKIP by the rules in config |
| Report | `docs/data/<date>.json` rendered by `docs/index.html`: themes, numbered papers, checkboxes, **Copy NotebookLM links** |

Everything tunable — keywords, sources, venue tiers, big-tech orgs, themes, verdict thresholds, models, cost cap —
lives in [`config.yaml`](config.yaml).

## Setup (one time)

1. **API key:** Settings → Secrets and variables → Actions → New repository secret → `ANTHROPIC_API_KEY`.
   Optional: `OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` (your OpenReview login) — OpenReview refuses
   anonymous API calls from GitHub's servers, so without these the OpenReview source is skipped.
2. **Pages:** Settings → Pages → Source: *Deploy from a branch* → `main` / `/docs`.
3. **First run:** Actions → *Brain FM digest* → *Run workflow* → `lookback_days: 28` for a backlog.

The schedule runs weekdays at 12:56 UTC.

## Run locally

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python -m digest.main --lookback 7          # full run
python -m digest.main --lookback 7 --dry-run  # fetch/filter/rank only, no model calls, no state update
python -m http.server -d docs               # view the report at http://localhost:8000
```

## Cost

Typical day: a few dozen abstracts screened (fractions of a cent each) plus up to `max_assess_per_run`
full-text assessments (a few cents each). Lower `max_assess_per_run` or switch models in `config.yaml` to cut cost.

Scores are an automated screening to decide what to read — not peer review.
