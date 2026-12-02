"""The only parts that need a model: relevance/theme screening and the full-text quality pass."""
from __future__ import annotations

import io
import json
import logging
import re

import requests

log = logging.getLogger(__name__)

SCREEN_SYSTEM = """You screen papers for an EEG/neuro-AI researcher who builds brain foundation models.
RELEVANT = large-scale pretraining or general-purpose / foundation models for neural data (EEG, MEG, iEEG/ECoG,
fMRI, fNIRS, spikes, other neural recordings); brain decoding/BCI with pretrained or foundation models;
brain–language/vision/audio alignment; benchmarks, datasets or evaluation studies for such models;
scaling, transfer, interpretability of such models.
NOT relevant: small task-specific models trained from scratch on one dataset, non-neural biosignals only (ECG/EMG
alone), pure neuroscience without a learned general model, generic ML with no neural data."""

SCREEN_USER = """Classify each paper. Themes (choose exactly one primary, optionally one secondary):
{themes}

Return ONLY a JSON array, one object per paper, same order:
[{{"i": <index>, "relevant": true|false, "theme": "<theme>", "secondary_theme": "<theme or empty>",
   "modality": "<EEG|MEG|fMRI|iEEG/ECoG|fNIRS|spikes|multi|other>", "one_line": "<=20 words: what is new"}}]

Papers:
{papers}"""

ASSESS_SYSTEM = """You are a skeptical senior reviewer screening brain foundation-model papers (EEG/MEG/iEEG/fMRI/...)
for a researcher deciding what deserves attention. This is triage, not peer review: be specific and terse."""

ASSESS_USER = """Assess this paper. Read the methods and experiments, not just the abstract.

NOVELTY 1-5: 5 = new paradigm/objective/capability; 4 = clearly new method or major resource; 3 = meaningful new
combination or solid new resource; 2 = modest variation; 1 = incremental tweak of an existing model.
RIGOR 1-5, considering: subject-/session-level splits with no leakage; number and diversity of datasets; strong
baselines (existing brain FMs such as LaBraM, BIOT, CBraMod, EEGPT, BrainBERT, Brant, BrainLM, or the modality's
equivalents — not just CNNs); ablations; seeds/variance or statistical tests; fair tuning budgets;
code/weights/data released; claims supported by evidence.

Return ONLY a JSON object:
{{"novelty": 1-5, "rigor": 1-5, "llm_verdict": "MUST-READ|SKIM|SKIP",
  "whats_new": "<=25 words",
  "strength": "<=15 words", "weakness": "<=15 words, the main red flag",
  "theme": "<one of: {themes}>", "secondary_theme": "<theme or empty>",
  "modality": "<EEG|MEG|fMRI|iEEG/ECoG|fNIRS|spikes|multi|other>",
  "affiliations": ["<institutions as written in the paper>"],
  "bigtech_orgs": ["<any of Meta, Google/DeepMind, Microsoft, Apple, NVIDIA, OpenAI, Anthropic, Amazon among the authors' affiliations>"],
  "venue_claim": "<accepted venue stated in the paper, or empty>",
  "code_url": "<code/weights URL or empty>",
  "read_level": "full text|abstract only"}}

Title: {title}
Authors: {authors}
Known venue: {venue}
--- TEXT ({read_level}) ---
{text}"""


def _client():
    import anthropic
    return anthropic.Anthropic()


def _json(text: str):
    m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if not m:
        raise ValueError(f"no JSON in model output: {text[:200]}")
    return json.loads(m.group(1))


def _ask(model: str, system: str, user: str, max_tokens: int) -> str:
    msg = _client().messages.create(
        model=model, max_tokens=max_tokens, system=system,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def screen(papers: list[dict], cfg: dict, batch: int = 15) -> list[dict]:
    """Annotate each paper with relevant/theme/modality/one_line. Returns relevant ones."""
    themes = "\n".join(f"- {t}" for t in cfg["themes"])
    keep = []
    for s in range(0, len(papers), batch):
        chunk = papers[s:s + batch]
        listing = "\n\n".join(
            f"[{i}] {p['title']}\n{p['abstract'][:2500]}" for i, p in enumerate(chunk)
        )
        out = _json(_ask(cfg["models"]["screen"], SCREEN_SYSTEM,
                         SCREEN_USER.format(themes=themes, papers=listing), 4000))
        for o in out:
            i = int(o.get("i", -1))
            if 0 <= i < len(chunk) and o.get("relevant"):
                p = chunk[i]
                p.update(theme=_theme(o.get("theme"), cfg), secondary_theme=o.get("secondary_theme") or "",
                         modality=o.get("modality", ""), whats_new=o.get("one_line", ""))
                keep.append(p)
    log.info("screen: %d/%d relevant", len(keep), len(papers))
    return keep


def _theme(t, cfg):
    return t if t in cfg["themes"] else "Other"


# ---------------------------------------------------------------- full text
def fetch_text(p: dict, limit: int) -> tuple[str, str]:
    """Best-effort full text: arXiv HTML -> PDF -> abstract."""
    headers = {"User-Agent": "brain-fm-digest/0.1"}
    urls = [u for u in (p.get("fulltext_url"), p.get("url_pdf")) if u]
    for u in urls:
        try:
            r = requests.get(u, headers=headers, timeout=60)
            if r.status_code != 200:
                continue
            ctype = r.headers.get("content-type", "")
            if "pdf" in ctype or u.endswith(".pdf") or "/pdf" in u:
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(r.content))
                text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:40])
            else:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(r.text, "html.parser")
                for t in soup(["script", "style", "nav", "header", "footer"]):
                    t.decompose()
                text = soup.get_text(" ", strip=True)
            if len(text) > 3000:
                return text[:limit], "full text"
        except Exception as e:  # noqa: BLE001
            log.warning("fulltext %s: %s", u, e)
    return p.get("abstract", ""), "abstract only"


def assess(p: dict, cfg: dict) -> dict:
    text, level = fetch_text(p, cfg["max_fulltext_chars"])
    out = _json(_ask(
        cfg["models"]["assess"], ASSESS_SYSTEM,
        ASSESS_USER.format(
            themes=", ".join(cfg["themes"]), title=p["title"], authors=", ".join(p["authors"][:30]),
            venue=p.get("venue") or "none known", read_level=level, text=text,
        ),
        1500,
    ))
    p["novelty"] = _clip(out.get("novelty"))
    p["rigor"] = _clip(out.get("rigor"))
    p["llm_verdict"] = out.get("llm_verdict", "")
    p["whats_new"] = out.get("whats_new") or p.get("whats_new", "")
    p["strength"] = out.get("strength", "")
    p["weakness"] = out.get("weakness", "")
    p["theme"] = _theme(out.get("theme") or p.get("theme"), cfg)
    p["secondary_theme"] = out.get("secondary_theme") or p.get("secondary_theme", "")
    p["modality"] = out.get("modality") or p.get("modality", "")
    p["affiliations"] = sorted(set(p.get("affiliations") or []) | set(out.get("affiliations") or []))
    p["bigtech_llm"] = out.get("bigtech_orgs") or []
    if out.get("venue_claim"):
        p["venue_text"] = " | ".join(x for x in (p.get("venue_text"), out["venue_claim"]) if x)
    p["code_url"] = p.get("code_url") or out.get("code_url", "")
    p["read_level"] = level if out.get("read_level") != "abstract only" else "abstract only"
    return p


def _clip(x):
    try:
        return max(1, min(5, int(x)))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- report summary
SUMMARY_SYSTEM = """You write the opening briefing of a research digest for one reader. Be concrete and opinionated,
like a sharp colleague telling them what matters this week and why. No hype words, no filler."""

SUMMARY_USER = """Reader: {profile}

Below are this digest's screened papers (id, venue tier, scores, notes). Write the briefing.

Return ONLY a JSON object:
{{"headline": "2-3 sentences: the single most important takeaway(s) of this batch for this reader",
  "trends": [{{"title": "<=8 words", "detail": "1-2 sentences on the pattern across papers", "paper_ids": ["<id>", ...]}}],
  "highlights": [{{"id": "<id>", "what": "1 sentence: what the paper does and finds",
                  "why": "1-2 sentences: why THIS reader should read it (connect to their work)",
                  "caveat": "<=15 words: what to be skeptical about"}}],
  "skip_note": "1 sentence on what was filtered out / common weaknesses, or empty"}}

Rules: 2-4 trends; 3-6 highlights, ordered by importance to the reader (not only by score — a lower-scored paper
that directly challenges or helps their work can rank high). Use only ids from the list. Don't invent results.

Papers:
{papers}"""


def summarize(papers: list[dict], cfg: dict) -> dict | None:
    pool = [p for p in papers if p.get("verdict") in ("MUST-READ", "SKIM", "UNREVIEWED")][:45]
    if not pool:
        return None
    listing = "\n".join(
        f"- id={p['id']} | {p['title']} | {p.get('rank_tier')}{' ★' + ','.join(p['bigtech']) if p.get('bigtech') else ''}"
        f" | {p.get('venue') or 'preprint'} | theme={p.get('theme')} | N{p.get('novelty')}/R{p.get('rigor')} {p.get('verdict')}"
        f" | new: {p.get('whats_new', '')} | +{p.get('strength', '')} | -{p.get('weakness', '')}"
        for p in pool
    )
    out = _json(_ask(cfg["models"]["assess"], SUMMARY_SYSTEM,
                     SUMMARY_USER.format(profile=cfg.get("reader_profile", "").strip(), papers=listing), 3000))
    ids = {p["id"] for p in pool}
    out["highlights"] = [h for h in out.get("highlights", []) if h.get("id") in ids]
    for t in out.get("trends", []):
        t["paper_ids"] = [i for i in t.get("paper_ids", []) if i in ids]
    return out
