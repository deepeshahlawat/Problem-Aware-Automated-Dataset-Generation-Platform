"""Source catalogs for Stage 2 (design spec section 10, decision D4).

Curated sources first, live search second:
  * LocalManifestCatalog  - hand-downloaded open files listed in data/sources.json
  * CuratedContextCatalog - known context sources (OSM metro, circle rates, ...)
                            in configs/context_sources.json
  * HuggingFaceCatalog    - live search of the Hugging Face Hub (no key needed)

Catalogs only describe sources and read a small real sample; they never invent
columns or values. Every HTTP request counts against the run's page budget.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

from dsagent.llm.budget import Budget, BudgetExceeded
from dsagent.schemas.source import SourceDescriptor
from dsagent.schemas.spec import DatasetSpec
from dsagent.text import norm


class Catalog(Protocol):
    name: str

    def find(self, spec: DatasetSpec) -> list[SourceDescriptor]: ...


def detect_separator(path: Path, declared: str | None = None) -> str:
    """',' ';' tab or '|', from the manifest if declared, else sniffed from the header.
    (UCI files such as Bank Marketing and Wine Quality use ';'.)"""
    if declared:
        return declared
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
        head = fh.read(8192)
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        first = head.splitlines()[0] if head else ""
        return max(",;\t|", key=first.count)


def read_csv_sample(path: Path, max_rows: int, separator: str | None = None) -> tuple[list[str], list[dict], int]:
    """Header, first `max_rows` rows, and total row count of a CSV file."""
    sep = detect_separator(path, separator)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with path.open(newline="", encoding=enc) as fh:
                reader = csv.DictReader(fh, delimiter=sep)
                columns = list(reader.fieldnames or [])
                rows, total = [], 0
                for row in reader:
                    total += 1
                    if len(rows) < max_rows:
                        rows.append(row)
                return columns, rows, total
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


class LocalManifestCatalog:
    """Hand-downloaded files. Manifest entries are SourceDescriptor fields plus `path`
    (relative to the manifest's folder). Missing files are reported, not guessed."""

    name = "local"

    def __init__(self, manifest_path: Path, sample_rows: int = 200) -> None:
        self.manifest_path = Path(manifest_path)
        self.sample_rows = sample_rows
        self.warnings: list[str] = []

    def find(self, spec: DatasetSpec) -> list[SourceDescriptor]:
        if not self.manifest_path.exists():
            self.warnings.append(f"no local manifest at {self.manifest_path}")
            return []
        entries = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        out = []
        for e in entries:
            e = dict(e)
            rel = e.pop("path", None)
            if rel:
                p = (self.manifest_path.parent / rel).resolve()
                if not p.exists():
                    self.warnings.append(f"{e.get('source_id')}: file not found ({rel})")
                    continue
                e["local_path"] = str(p)
                if p.suffix.lower() == ".csv":
                    cols, rows, total = read_csv_sample(p, self.sample_rows, e.get("separator"))
                    # Attributes constant over the whole file (wine colour, a city, a year)
                    # become real columns, so they can be matched and modelled like any other.
                    fixed = e.get("fixed_values") or {}
                    cols = cols + [k for k in fixed if k not in cols]
                    rows = [{**r, **fixed} for r in rows]
                    e.setdefault("columns", cols)
                    e["sample_rows"] = rows
                    e.setdefault("est_rows", total)
            e.setdefault("kind", "file")
            e.setdefault("url", f"file://{rel}" if rel else "")
            out.append(SourceDescriptor(**e, catalog=self.name))
        return out


class CuratedContextCatalog:
    """Known context sources. Kept only if their region is global or matches the spec."""

    name = "curated"

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = Path(registry_path)

    def find(self, spec: DatasetSpec) -> list[SourceDescriptor]:
        if not self.registry_path.exists():
            return []
        entries = json.loads(self.registry_path.read_text(encoding="utf-8"))
        region = (spec.region or "").lower()
        out = []
        for e in entries:
            src = SourceDescriptor(**e, catalog=self.name)
            if src.region and (not region or src.region.lower() not in region):  # e.g. Delhi in "delhi, india"
                continue
            out.append(src)
        return out


_STOP = {
    "i", "we", "want", "would", "like", "to", "predict", "predicting", "estimate", "forecast",
    "classify", "the", "a", "an", "of", "in", "for", "from", "its", "it", "will", "whether",
    "next", "year", "based", "on", "using", "and", "or", "with", "what", "which", "per",
    # verbs, pronouns and generic words that never name a dataset
    "is", "are", "be", "been", "being", "was", "were", "has", "have", "had", "do", "does", "did",
    "can", "could", "should", "may", "might", "get", "gets", "got", "make", "made", "given",
    "their", "his", "her", "my", "our", "your", "they", "them", "this", "that", "these", "those",
    "how", "many", "much", "if", "at", "by", "as", "into", "about", "after", "before", "when",
    "number", "amount", "value", "values", "total", "level", "count", "rate", "score",
    "some", "any", "each", "every", "who", "whose", "where", "not", "no", "yes",
    "data", "dataset", "model", "prediction", "predictions", "probability", "likely",
    # units and currencies (a column's unit, never a topic)
    "inr", "usd", "eur", "gbp", "rs", "rupee", "rupees", "dollar", "dollars", "euro", "euros",
    "lakh", "lakhs", "crore", "crores", "km", "kg", "kgs", "cm", "mm", "sqft", "sqm", "pct", "percent",
}
# Fine inside a phrase ('used car'), useless as a search on their own.
_SINGLE_SKIP = {"used", "new", "old", "good", "bad", "high", "low", "big", "small", "city", "day",
                "daily", "monthly", "yearly", "annual", "average", "mean", "final", "current", "future"}


def _singular_word(w: str) -> str:
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def search_queries(spec: DatasetSpec, max_queries: int = 4) -> list[str]:
    """Search terms for a catalog that matches dataset names.

    Short topical phrases work best ('house price', 'diabetes'). Only words that are
    adjacent in the problem sentence form a phrase, so filler such as 'has' or 'their'
    never ends up in a query. Order: phrases containing a target word, then the target
    words, then other phrases, then single topic words. The region is checked
    afterwards, not searched.
    """
    region_words = set(norm(spec.region or "").split("_"))
    drop = _STOP | region_words
    runs: list[list[str]] = [[]]  # runs of content words adjacent in the sentence
    for w in re.findall(r"[a-z0-9]+", spec.problem_text.lower()):
        if w in drop or w.isdigit():
            if runs[-1]:
                runs.append([])
        else:
            runs[-1].append(_singular_word(w))
    runs = [r for r in runs if r]
    words = [w for r in runs for w in r]
    target_words = [w for w in norm(spec.target.name).split("_") if w not in drop and not w.isdigit()]
    target_stems = {_singular_word(w) for w in target_words}
    pairs = [f"{r[i]} {r[i + 1]}" for r in runs for i in range(len(r) - 1)]

    queries: list[str] = []
    queries += [p for p in pairs if set(p.split()) & target_stems]
    queries += [w for w in target_words if len(w) > 2 and w not in _SINGLE_SKIP]
    queries += [p for p in pairs if not set(p.split()) & target_stems]
    queries += [w for w in words if len(w) > 2 and w not in _SINGLE_SKIP]
    seen, out = set(), []
    for q in queries:
        stem = " ".join(_singular_word(x) for x in q.split())
        if stem not in seen:
            seen.add(stem)
            out.append(q)
    return out[:max_queries]


def pick_split(splits: list[dict]) -> dict:
    """The split the catalog samples and acquisition downloads: 'train' of the first
    config that has one, else the first split listed."""
    if not splits:
        raise RuntimeError("no splits")
    return next((s for s in splits if s["split"] == "train"), splits[0])


def rank_hits(hits: list[dict]) -> list[dict]:
    """Drop datasets the Hub tags as text-only (abstracts, Q&A, chat); put tabular ones
    first, then untagged ones, each by downloads."""
    def mods(h):
        return {t.split(":", 1)[1] for t in h.get("tags", []) if t.startswith("modality:")}
    kept = [h for h in hits if not (mods(h) and "tabular" not in mods(h))]
    return sorted(kept, key=lambda h: ("tabular" not in mods(h), -(h.get("downloads") or 0)))


class HuggingFaceCatalog:
    """Live Hub search + datasets-server column sample (first rows only)."""

    name = "huggingface"
    API = "https://huggingface.co/api/datasets"
    SERVER = "https://datasets-server.huggingface.co"

    def __init__(self, budget: Budget, user_agent: str, limit: int = 8, http_client=None) -> None:
        if http_client is None:
            import httpx

            http_client = httpx.Client(timeout=30, headers={"User-Agent": user_agent})
        self.http = http_client
        self.budget = budget
        self.limit = limit
        self.warnings: list[str] = []

    def _get(self, url: str):
        self.budget.record_page()
        r = self.http.get(url)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} for {url}")
        return r.json()

    def find(self, spec: DatasetSpec) -> list[SourceDescriptor]:
        per_query: list[list[dict]] = []
        for q in search_queries(spec):
            try:
                hits = self._get(f"{self.API}?search={quote(q)}&limit={3 * self.limit}&full=true")
            except BudgetExceeded:
                raise  # a budget cap stops the run; it is not a network failure
            except Exception as exc:  # network problems degrade to fewer sources
                self.warnings.append(f"search '{q}' failed: {exc}")
                continue
            per_query.append(rank_hits(hits))
        # The first query is the most specific (it carries the target), so it gets two
        # slots per round; the others one each. Stops when `limit` datasets are chosen.
        seen: dict[str, dict] = {}
        pos = [0] * len(per_query)
        while len(seen) < self.limit and any(p < len(h) for p, h in zip(pos, per_query)):
            for i, hits in enumerate(per_query):
                for _ in range(2 if i == 0 else 1):
                    while pos[i] < len(hits) and hits[pos[i]]["id"] in seen:
                        pos[i] += 1
                    if pos[i] < len(hits) and len(seen) < self.limit:
                        seen[hits[pos[i]]["id"]] = hits[pos[i]]
                        pos[i] += 1
        out = []
        for ds_id, h in list(seen.items())[: self.limit]:
            try:
                out.append(self._describe(ds_id, h))
            except BudgetExceeded:
                raise  # a budget cap stops the run; it is not a network failure
            except Exception as exc:
                self.warnings.append(f"{ds_id}: no column sample ({exc})")
        return out

    def _describe(self, ds_id: str, hit: dict) -> SourceDescriptor:
        splits = self._get(f"{self.SERVER}/splits?dataset={quote(ds_id, safe='')}")["splits"]
        sp = pick_split(splits)
        fr = self._get(
            f"{self.SERVER}/first-rows?dataset={quote(ds_id, safe='')}"
            f"&config={quote(sp['config'])}&split={quote(sp['split'])}"
        )
        columns = [f["name"] for f in fr.get("features", [])]
        rows = [r["row"] for r in fr.get("rows", [])]
        card = hit.get("cardData") or {}
        lic = card.get("license")
        if isinstance(lic, list):
            lic = lic[0] if lic else None
        if not lic:
            lic = next((t.split(":", 1)[1] for t in hit.get("tags", []) if t.startswith("license:")), None)
        modified = hit.get("lastModified")
        n_rows = None
        try:
            size = self._get(f"{self.SERVER}/size?dataset={quote(ds_id, safe='')}").get("size", {})
            n_rows = next((x.get("num_rows") for x in size.get("splits", [])
                           if x.get("config") == sp["config"] and x.get("split") == sp["split"]), None)
        except BudgetExceeded:
            raise
        except Exception:
            pass  # row count unknown: the sample size stands in
        return SourceDescriptor(
            source_id=f"hf:{ds_id}",
            title=ds_id,
            url=f"https://huggingface.co/datasets/{ds_id}",
            kind="open_repo",
            role="entity",
            authority_class="community",
            licence=lic,
            last_updated=datetime.fromisoformat(modified.replace("Z", "+00:00")) if modified else None,
            columns=columns,
            sample_rows=rows,
            est_rows=n_rows,
            catalog=self.name,
            notes=(f"downloads={hit.get('downloads')}; config={sp['config']}; split={sp['split']}; "
                   f"sample of {len(rows)} rows from datasets-server"),
        )
