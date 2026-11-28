"""Stage 3 (minimal): download a Hugging Face dataset chosen in Stage 2.

The Hub's datasets-server publishes every public dataset as Parquet, so acquisition
needs no scraping and no LLM: the same split that Stage 2 sampled is downloaded,
read with Polars and cast to text (Stage 4 parses every value itself, exactly as for
local CSV files). Downloads are capped in size and cached on disk, so a repeated run
reads the local copy instead of the network.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from urllib.parse import quote

import polars as pl

from dsagent.llm.budget import Budget
from dsagent.stages.discovery.catalogs import pick_split

SERVER = "https://datasets-server.huggingface.co"


class AcquisitionError(RuntimeError):
    pass


def _safe_name(ds_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", ds_id)


def _to_text(df: pl.DataFrame) -> pl.DataFrame:
    """Keep flat columns as text; drop nested ones (lists, structs, images), which are
    not tabular features."""
    keep = []
    for name, dtype in df.schema.items():
        if isinstance(dtype, (pl.List, pl.Array, pl.Struct, pl.Object)) or dtype == pl.Binary:
            continue
        keep.append(pl.col(name).cast(pl.Utf8, strict=False))
    if not keep:
        raise AcquisitionError("no flat (tabular) columns in this dataset")
    return df.select(keep)


def fetch_hf_table(
    ds_id: str,
    cache_dir: Path,
    *,
    budget: Budget | None = None,
    user_agent: str = "dsagent",
    max_bytes: int = 150_000_000,
    max_rows: int = 200_000,
    http_client=None,
    need_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Download the sampled split of `ds_id` as Parquet and return it as a text table.

    If the Hub has no Parquet export for the dataset (its automatic conversion sometimes
    fails), the repository's own CSV/TSV/Parquet files are tried instead: originals before
    'cleaned/scaled/encoded' derivatives, and only a file that has `need_columns`.
    """
    cache_dir = Path(cache_dir)
    cached = cache_dir / f"{_safe_name(ds_id)}.parquet"
    if cached.exists():
        return pl.read_parquet(cached).head(max_rows)

    if http_client is None:
        import httpx

        http_client = httpx.Client(timeout=120, follow_redirects=True, headers={"User-Agent": user_agent})

    def get(url: str):
        if budget is not None:
            budget.record_page()
        r = http_client.get(url)
        if r.status_code != 200:
            raise AcquisitionError(f"HTTP {r.status_code} for {url}")
        return r

    q = quote(ds_id, safe="")
    sp = pick_split(get(f"{SERVER}/splits?dataset={q}").json()["splits"])
    files = [f for f in get(f"{SERVER}/parquet?dataset={q}").json().get("parquet_files", [])
             if f.get("config") == sp["config"] and f.get("split") == sp["split"]]
    if not files:
        table = _from_repo_files(ds_id, get, cache_dir, max_bytes, max_rows, need_columns or [])
        cache_dir.mkdir(parents=True, exist_ok=True)
        table.write_parquet(cached)
        return table

    frames, total_bytes, total_rows = [], 0, 0
    for f in files:
        if total_bytes + (f.get("size") or 0) > max_bytes or total_rows >= max_rows:
            break
        df = pl.read_parquet(io.BytesIO(get(f["url"]).content))
        frames.append(_to_text(df))
        total_bytes += f.get("size") or 0
        total_rows += df.height
    if not frames:
        raise AcquisitionError(f"{ds_id}: first Parquet file is larger than the {max_bytes:,}-byte cap")
    table = pl.concat(frames, how="diagonal_relaxed").head(max_rows)
    cache_dir.mkdir(parents=True, exist_ok=True)
    table.write_parquet(cached)
    return table


_DERIVED = ("clean", "scaled", "encoded", "processed", "normalized", "normalised", "preprocessed", "transformed")


def _from_repo_files(ds_id, get, cache_dir: Path, max_bytes: int, max_rows: int, need: list[str]) -> pl.DataFrame:
    from dsagent.stages.discovery.catalogs import detect_separator

    info = get(f"https://huggingface.co/api/datasets/{quote(ds_id, safe='/')}").json()
    files = [x["rfilename"] for x in info.get("siblings", [])
             if x["rfilename"].lower().endswith((".csv", ".tsv", ".parquet"))]
    if not files:
        raise AcquisitionError(f"{ds_id}: no Parquet export and no CSV/TSV/Parquet file in the repository")

    def rank(name: str):
        low = name.lower()
        return (any(d in low for d in _DERIVED), "test" in low, "train" not in low and "original" not in low
                and "raw" not in low, len(name))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tried = []
    for name in sorted(files, key=rank)[:4]:
        r = get(f"https://huggingface.co/datasets/{ds_id}/resolve/main/{quote(name)}")
        if len(r.content) > max_bytes:
            tried.append(f"{name} (too large)")
            continue
        if name.lower().endswith(".parquet"):
            df = pl.read_parquet(io.BytesIO(r.content))
        else:
            tmp = cache_dir / f"{_safe_name(ds_id)}__{_safe_name(name)}"
            tmp.write_bytes(r.content)
            df = pl.read_csv(tmp, infer_schema=False, encoding="utf8-lossy", separator=detect_separator(tmp, None),
                             truncate_ragged_lines=True)
            tmp.unlink(missing_ok=True)
        if need and not all(c in df.columns for c in need):
            tried.append(f"{name} (missing {', '.join(c for c in need if c not in df.columns)})")
            continue
        return _to_text(df).head(max_rows)
    raise AcquisitionError(f"{ds_id}: no usable repository file ({'; '.join(tried)})")
