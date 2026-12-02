"""Fetch candidate papers from arXiv, bioRxiv/medRxiv, OpenAlex and OpenReview.

Every fetcher returns a list of dicts with a common schema (see `paper()`),
and never raises: a failing source is logged and skipped.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
import time
import xml.etree.ElementTree as ET

import requests

log = logging.getLogger(__name__)
UA = {"User-Agent": "brain-fm-digest/0.1 (+https://github.com/dungscout96/brain-fm-digest)"}


def paper(**kw) -> dict:
    base = dict(
        id="", source="", title="", abstract="", authors=[], affiliations=[],
        published="", venue="", venue_text="", url_abs="", url_pdf="",
        url_notebook="", code_url="", fulltext_url="",
    )
    base.update(kw)
    base["title"] = re.sub(r"\s+", " ", base["title"]).strip()
    base["abstract"] = re.sub(r"\s+", " ", base["abstract"] or "").strip()
    return base


def _get(url, params=None, timeout=60, tries=3, extra_headers=None):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers={**UA, **(extra_headers or {})}, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code}")
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            log.warning("retry %s (%s)", url, e)
            time.sleep(5 * (i + 1))


# ---------------------------------------------------------------- arXiv
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _or(field, terms):
    parts = []
    for t in terms:
        t = t.strip()
        parts.append(f'{field}:"{t}"' if " " in t or "-" in t else f"{field}:{t}")
    return "(" + " OR ".join(parts) + ")"


def fetch_arxiv(cfg: dict, cutoff: dt.date) -> list[dict]:
    c = cfg["sources"]["arxiv"]
    q = (
        _or("cat", c["categories"])
        + " AND "
        + _or("abs", cfg["keywords"]["modality"])
        + " AND "
        + _or("abs", cfg["keywords"]["method"])
    )
    out, start, page = [], 0, 100
    while start < c.get("max_results", 400):
        r = _get(
            "https://export.arxiv.org/api/query",
            params=dict(search_query=q, start=start, max_results=page,
                        sortBy="submittedDate", sortOrder="descending"),
        )
        root = ET.fromstring(r.content)
        entries = root.findall("a:entry", ATOM)
        if not entries:
            break
        stop = False
        for e in entries:
            published = e.findtext("a:published", "", ATOM)[:10]
            if published and dt.date.fromisoformat(published) < cutoff:
                stop = True
                continue
            aid = e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]
            aid_nov = re.sub(r"v\d+$", "", aid)
            comment = e.findtext("arxiv:comment", "", ATOM) or ""
            jref = e.findtext("arxiv:journal_ref", "", ATOM) or ""
            affs = [x.text for x in e.findall("a:author/arxiv:affiliation", ATOM) if x.text]
            out.append(paper(
                id=f"arxiv:{aid_nov}", source="arXiv",
                title=e.findtext("a:title", "", ATOM),
                abstract=e.findtext("a:summary", "", ATOM),
                authors=[a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)],
                affiliations=affs, published=published,
                venue=jref, venue_text=" | ".join(x for x in (jref, comment) if x),
                url_abs=f"https://arxiv.org/abs/{aid_nov}",
                url_pdf=f"https://arxiv.org/pdf/{aid_nov}",
                url_notebook=f"https://arxiv.org/abs/{aid_nov}",
                fulltext_url=f"https://arxiv.org/html/{aid}",
                arxiv_id=aid_nov,
            ))
        if stop or len(entries) < page:
            break
        start += page
        time.sleep(3)  # arXiv API etiquette
    log.info("arXiv: %d candidates", len(out))
    return out


def fetch_arxiv_rss(cfg: dict, cutoff: dt.date) -> list[dict]:
    """Latest arXiv announcement for the configured categories (one request; works where the API is blocked)."""
    cats = "+".join(cfg["sources"]["arxiv"]["categories"])
    r = _get(f"https://rss.arxiv.org/rss/{cats}")
    root = ET.fromstring(r.content)
    dc = "{http://purl.org/dc/elements/1.1/}"
    ns_arxiv = "{http://arxiv.org/schemas/atom}"
    out = []
    for it in root.iter("item"):
        if (it.findtext(f"{ns_arxiv}announce_type") or "new").strip() not in ("new", "cross"):
            continue
        desc = it.findtext("description") or ""
        m = re.search(r"arXiv:(\d{4}\.\d{4,5})(v\d+)?", desc) or re.search(r"(\d{4}\.\d{4,5})", it.findtext("link") or "")
        if not m:
            continue
        aid = m.group(1)
        abstract = desc.split("Abstract:", 1)[-1]
        pub = it.findtext("pubDate") or ""
        try:
            published = dt.datetime.strptime(pub[:16], "%a, %d %b %Y").date().isoformat()
        except ValueError:
            published = dt.date.today().isoformat()
        out.append(paper(
            id=f"arxiv:{aid}", source="arXiv",
            title=it.findtext("title") or "", abstract=abstract,
            authors=[a.strip() for a in (it.findtext(f"{dc}creator") or "").split(",") if a.strip()],
            published=published,
            url_abs=f"https://arxiv.org/abs/{aid}", url_pdf=f"https://arxiv.org/pdf/{aid}",
            url_notebook=f"https://arxiv.org/abs/{aid}", fulltext_url=f"https://arxiv.org/html/{aid}",
            arxiv_id=aid,
        ))
    log.info("arXiv RSS: %d candidates (pre-keyword filter)", len(out))
    return out


# ---------------------------------------------------------------- bioRxiv / medRxiv
def fetch_biorxiv(cfg: dict, cutoff: dt.date) -> list[dict]:
    c = cfg["sources"]["biorxiv"]
    cats = {x.lower() for x in c["categories"]}
    today = dt.date.today()
    out = []
    for server in c["servers"]:
        cursor = 0
        while True:
            r = _get(f"https://api.biorxiv.org/details/{server}/{cutoff}/{today}/{cursor}")
            js = r.json()
            coll = js.get("collection", [])
            for p in coll:
                if p.get("category", "").lower() not in cats:
                    continue
                doi = p["doi"]
                ver = p.get("version", "1")
                out.append(paper(
                    id=f"doi:{doi.lower()}", source=server,
                    title=p.get("title", ""), abstract=p.get("abstract", ""),
                    authors=[a.strip() for a in p.get("authors", "").split(";") if a.strip()],
                    affiliations=[p.get("author_corresponding_institution", "")],
                    published=p.get("date", ""),
                    venue="" if p.get("published", "NA") == "NA" else f"published: {p['published']}",
                    url_abs=f"https://www.{server}.org/content/{doi}v{ver}",
                    url_pdf=f"https://www.{server}.org/content/{doi}v{ver}.full.pdf",
                    url_notebook=f"https://www.{server}.org/content/{doi}v{ver}",
                    fulltext_url=f"https://www.{server}.org/content/{doi}v{ver}.full",
                ))
            msg = (js.get("messages") or [{}])[0]
            total = int(msg.get("total", 0) or 0)
            cursor += int(msg.get("count", 0) or 0)
            if not coll or cursor >= total:
                break
            time.sleep(1)
    log.info("bioRxiv/medRxiv: %d candidates (pre-keyword filter)", len(out))
    return out


# ---------------------------------------------------------------- OpenAlex
def _inv_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def openalex_work_to_paper(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = (loc.get("source") or {}).get("display_name") or ""
    doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
    affs = sorted({
        inst.get("display_name", "")
        for a in w.get("authorships", []) for inst in a.get("institutions", [])
        if inst.get("display_name")
    })
    oa = (w.get("best_oa_location") or {}).get("pdf_url") or ""
    landing = loc.get("landing_page_url") or (f"https://doi.org/{doi}" if doi else w.get("id", ""))
    arx = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi)
    return paper(
        id=f"arxiv:{arx.group(1)}" if arx else (f"doi:{doi}" if doi else f"openalex:{w['id'].rsplit('/', 1)[-1]}"),
        source="OpenAlex",
        title=w.get("title") or w.get("display_name") or "",
        abstract=_inv_abstract(w.get("abstract_inverted_index")),
        authors=[(a.get("author") or {}).get("display_name", "") for a in w.get("authorships", [])],
        affiliations=affs, published=w.get("publication_date", ""),
        venue="" if src.lower() in ("arxiv", "arxiv (cornell university)", "biorxiv", "medrxiv") else src,
        venue_text=src,
        url_abs=landing, url_pdf=oa, url_notebook=f"https://arxiv.org/abs/{arx.group(1)}" if arx else landing,
        fulltext_url=oa or landing,
    )


def fetch_openalex(cfg: dict, cutoff: dt.date) -> list[dict]:
    c = cfg["sources"]["openalex"]
    base = {"per-page": 100, "filter": f"from_publication_date:{cutoff},type:article|preprint"}
    if c.get("mailto"):
        base["mailto"] = c["mailto"]
    out = {}
    for q in c["queries"]:
        r = _get("https://api.openalex.org/works", params={**base, "search": q})
        for w in r.json().get("results", []):
            p = openalex_work_to_paper(w)
            out[p["id"]] = p
        time.sleep(0.5)
    log.info("OpenAlex: %d candidates", len(out))
    return list(out.values())


def openalex_lookup_arxiv(arxiv_id: str, mailto: str = "") -> dict | None:
    """Affiliations/venue for an arXiv paper via its DataCite DOI."""
    try:
        params = {"mailto": mailto} if mailto else None
        r = _get(f"https://api.openalex.org/works/doi:10.48550/arXiv.{arxiv_id}", params=params, tries=1)
        return openalex_work_to_paper(r.json())
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- OpenReview
def _openreview_headers() -> dict:
    """Log in if OPENREVIEW_USERNAME / OPENREVIEW_PASSWORD are set (anonymous access is often refused)."""
    import os
    user, pw = os.environ.get("OPENREVIEW_USERNAME"), os.environ.get("OPENREVIEW_PASSWORD")
    if not (user and pw):
        return {}
    r = requests.post("https://api2.openreview.net/login", json={"id": user, "password": pw}, headers=UA, timeout=60)
    r.raise_for_status()
    return {"Authorization": f"Bearer {r.json()['token']}"}


def fetch_openreview(cfg: dict, cutoff: dt.date) -> list[dict]:
    out = []
    auth = _openreview_headers()
    for vid in cfg["sources"]["openreview"].get("venue_ids", []):
        offset = 0
        while True:
            r = _get("https://api2.openreview.net/notes",
                     params={"content.venueid": vid, "limit": 1000, "offset": offset}, extra_headers=auth)
            notes = r.json().get("notes", [])
            for n in notes:
                ct = n.get("content", {})
                v = lambda k: (ct.get(k) or {}).get("value", "") if isinstance(ct.get(k), dict) else ct.get(k, "")  # noqa: E731
                fid = n.get("forum") or n["id"]
                out.append(paper(
                    id=f"openreview:{fid}", source="OpenReview",
                    title=v("title"), abstract=v("abstract"),
                    authors=v("authors") or [], published=dt.date.fromtimestamp((n.get("pdate") or n.get("cdate", 0)) / 1000).isoformat(),
                    venue=v("venue") or vid, venue_text=v("venue") or vid,
                    url_abs=f"https://openreview.net/forum?id={fid}",
                    url_pdf=f"https://openreview.net/pdf?id={fid}",
                    url_notebook=f"https://openreview.net/forum?id={fid}",
                    fulltext_url=f"https://openreview.net/pdf?id={fid}",
                ))
            if len(notes) < 1000:
                break
            offset += 1000
            time.sleep(1)
    log.info("OpenReview: %d candidates (pre-keyword filter)", len(out))
    return out


# ---------------------------------------------------------------- NeurIPS accepted-papers list
def fetch_neurips_site(cfg: dict, cutoff: dt.date) -> list[dict]:
    """Accepted papers from neurips.cc's virtual-site data file (no date filter; seen-state handles repeats)."""
    out = []
    for year in cfg["sources"]["neurips_site"].get("years", []):
        r = _get(f"https://neurips.cc/static/virtual/data/neurips-{year}-orals-posters.json")
        js = r.json()
        items = js.get("results", js) if isinstance(js, dict) else js
        for it in items:
            title = it.get("name") or it.get("title") or ""
            authors, affs = [], []
            for a in it.get("authors") or []:
                if isinstance(a, dict):
                    authors.append(a.get("fullname") or a.get("name") or "")
                    if a.get("institution"):
                        affs.append(a["institution"])
                else:
                    authors.append(str(a))
            kind = it.get("eventtype") or it.get("type") or "Poster"
            site = it.get("virtualsite_url") or ""
            if site.startswith("/"):
                site = "https://neurips.cc" + site
            purl = it.get("paper_url") or site
            fid = re.search(r"id=([\w-]+)", purl or "")
            out.append(paper(
                id=f"openreview:{fid.group(1)}" if fid else f"neurips{year}:{it.get('id', title[:40])}",
                source="neurips.cc", title=title, abstract=it.get("abstract") or "",
                authors=authors, affiliations=sorted(set(affs)),
                published=f"{year}-12-01", venue=f"NeurIPS {year} ({kind})", venue_text=f"NeurIPS {year} {kind}",
                url_abs=site or purl, url_pdf=f"https://openreview.net/pdf?id={fid.group(1)}" if fid else "",
                url_notebook=site or purl, fulltext_url="",
            ))
    log.info("neurips.cc: %d accepted papers (pre-keyword filter)", len(out))
    return out


def openalex_find_arxiv_by_title(title: str, mailto: str = "") -> str | None:
    """Find an arXiv id for a paper known only by title (e.g. from the NeurIPS list)."""
    try:
        params = {"filter": f"title.search:{re.sub(r'[^\w\s-]', ' ', title)[:200]}", "per-page": 10}
        if mailto:
            params["mailto"] = mailto
        r = _get("https://api.openalex.org/works", params=params, tries=1)
        want = re.sub(r"[^a-z0-9]", "", title.lower())
        for w in r.json().get("results", []):
            got = re.sub(r"[^a-z0-9]", "", (w.get("title") or "").lower())
            if got != want:
                continue
            for loc in [w.get("primary_location") or {}] + (w.get("locations") or []):
                for u in (loc.get("landing_page_url") or "", loc.get("pdf_url") or ""):
                    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", u)
                    if m:
                        return m.group(1)
            m = re.search(r"arxiv\.(\d{4}\.\d{4,5})", (w.get("doi") or "").lower())
            if m:
                return m.group(1)
    except Exception:  # noqa: BLE001
        return None
    return None


FETCHERS = {
    "neurips_site": fetch_neurips_site,
    "arxiv_rss": fetch_arxiv_rss,
    "arxiv": fetch_arxiv,
    "biorxiv": fetch_biorxiv,
    "openalex": fetch_openalex,
    "openreview": fetch_openreview,
}


def fetch_all(cfg: dict, cutoff: dt.date) -> tuple[list[dict], dict]:
    papers, status = [], {}
    for name, fn in FETCHERS.items():
        src = "arxiv" if name == "arxiv_rss" else name
        if not cfg["sources"].get(src, {}).get("enabled", False):
            continue
        try:
            got = fn(cfg, cutoff)
            papers += got
            status[name] = f"ok ({len(got)})"
        except Exception as e:  # noqa: BLE001
            log.exception("source %s failed", name)
            status[name] = f"failed: {e}"
    return papers, status
