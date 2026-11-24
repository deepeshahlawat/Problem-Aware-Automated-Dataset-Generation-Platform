"""Generic capabilities added while validating five example problems (2026-11-24)."""
import json

import numpy as np
import polars as pl

from dsagent.config import Settings
from dsagent.schemas import DatasetSpec, Feature
from dsagent.stages.discovery.catalogs import LocalManifestCatalog, detect_separator, read_csv_sample
from dsagent.stages.integration.normalise import looks_like_date, looks_numeric
from dsagent.stages.integration.union import _extra
from dsagent.stages.relevance import run_relevance

S = Settings(_env_file=None)


def F(n, d="float"):
    return Feature(name=n, dtype=d, description=n)


def test_semicolon_csv_is_detected(tmp_path):
    p = tmp_path / "wine.csv"
    p.write_text('"fixed acidity";"alcohol";"quality"\n7.4;9.4;5\n7.8;9.8;5\n', encoding="utf-8")
    assert detect_separator(p) == ";"
    cols, rows, n = read_csv_sample(p, 10)
    assert cols == ["fixed acidity", "alcohol", "quality"] and rows[0]["alcohol"] == "9.4" and n == 2


def test_fixed_values_become_columns(tmp_path):
    (tmp_path / "red.csv").write_text("alcohol;quality\n9.4;5\n", encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps([{"source_id": "red", "title": "red wine", "path": "red.csv",
                                                   "role": "entity", "fixed_values": {"wine_type": "red"}}]))
    spec = DatasetSpec(problem_text="predict wine quality", task_type="regression", target=F("quality"),
                       features=[F("alcohol")])
    src = LocalManifestCatalog(tmp_path / "m.json").find(spec)[0]
    assert "wine_type" in src.columns and src.sample_rows[0]["wine_type"] == "red"


def test_dates_are_not_numbers():
    assert looks_like_date("2011-01-01") and not looks_numeric("2011-01-01")
    assert looks_numeric("2011") and not looks_like_date("2011")
    vals, dt = _extra(["2011-01-01", "2011-01-02"])
    assert dt == pl.Date and str(vals[0]) == "2011-01-01"


def test_additive_leak_is_blocked():
    rng = np.random.default_rng(0)
    n = 400
    casual, registered, temp = rng.integers(50, 3000, n), rng.integers(500, 6000, n), rng.uniform(0, 1, n)
    t = pl.DataFrame({"total": casual + registered, "temp": temp, "x_casual": casual, "x_registered": registered,
                      "_row_ref": [str(i) for i in range(n)]})
    spec = DatasetSpec(problem_text="predict daily bike rentals", task_type="regression", target=F("total"),
                       features=[F("temp")])
    tiers = {c.column: c.tier for c in run_relevance(t, spec, {}, None, S).columns}
    assert tiers["x_casual"] == tiers["x_registered"] == "leakage"
    assert tiers["temp"] != "leakage"
