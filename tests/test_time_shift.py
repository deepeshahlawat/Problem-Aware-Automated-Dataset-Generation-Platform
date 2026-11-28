"""Time-shifted features (found 2026-11-28 on a live AQI question): 'prev_day_no2' and the
target 'next_day_aqi' must be derived from same-day columns, not reported as missing."""

from datetime import datetime, timezone

import polars as pl
import pytest

from dsagent.config import Settings
from dsagent.llm import Budget, LLMCallCache, LLMClient
from dsagent.llm.client import BackendResult
from dsagent.pipeline import Job, approve_spec
from dsagent.schemas.source import SourceDescriptor
from dsagent.schemas.spec import DatasetSpec, Feature
from dsagent.stages.discovery import discover_sources
from dsagent.stages.discovery.matching import ColumnMatches, TargetVerdict
from dsagent.stages.temporal_shift import Shift, find_time_column, materialise, parse_shift, pick_group_column

S = Settings()
NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


def F(name, dtype="float", required=True):
    return Feature(name=name, dtype=dtype, description=name.replace("_", " "), required=required)


def aqi_spec():
    return DatasetSpec(problem_text="Predict the AQI of Indian cities", task_type="regression", region="India",
                       target=F("next_day_aqi"),
                       features=[F("prev_day_aqi"), F("prev_day_no2"), F("prev_day_pm25"), F("city", "category")])


def test_shift_names_parse_and_ordinary_names_do_not():
    assert parse_shift("prev_day_no2") == Shift("no2", "lag", "day", 1)
    assert parse_shift("next_day_aqi") == Shift("aqi", "lead", "day", 1)
    assert parse_shift("aqi_lag1") == Shift("aqi", "lag", None, 1)
    for plain in ("previous_campaign_outcome", "last_contact_month", "days_since_last_contact", "price"):
        assert parse_shift(plain) is None


def test_time_and_group_columns_are_found():
    rows = [{"City": "Delhi", "Date": "2020-01-01", "AQI": "300"}]
    assert find_time_column(["City", "Date", "AQI"], rows) == "Date"
    assert pick_group_column(["StationId", "City", "AQI"]) == "StationId"


def test_materialise_is_an_exact_time_join_per_group():
    df = pl.DataFrame({
        "City": ["Delhi", "Delhi", "Delhi", "Mumbai", "Mumbai"],
        "Date": ["2020-01-01", "2020-01-02", "2020-01-04", "2020-01-01", "2020-01-02"],  # Delhi skips 01-03
        "AQI": ["300", "310", "350", "90", "95"],
    })
    out, cols, notes = materialise(df, {"prev_day_aqi": ("AQI", Shift("aqi", "lag", "day", 1)),
                                        "next_day_aqi": ("AQI", Shift("aqi", "lead", "day", 1))}, "Date", "City")
    assert out["Date"].to_list() == df["Date"].to_list()  # row order kept
    assert out[cols["prev_day_aqi"]].to_list() == [None, "300", None, None, "90"]  # 01-04 has no 01-03
    assert out[cols["next_day_aqi"]].to_list() == ["310", None, None, "95", None]


class AnswerLLM:
    def call(self, *, model, system, user, schema, max_tokens):
        out = TargetVerdict(verdict="same", reason="t") if schema is TargetVerdict else ColumnMatches(matches=[])
        return BackendResult(out, "", model, 10, 5, "stop", 0.0001)


class OneAQITable:
    name = "huggingface"
    warnings: list = []

    def find(self, spec):
        rows = [{"City": "Delhi", "Date": f"2020-01-{d:02d}", "AQI": 300 + d, "NO2": 40, "PM25": 120}
                for d in range(1, 29)]
        return [SourceDescriptor(source_id="hf:x/india-city-aqi", title="India city day AQI", url="u", kind="open_repo",
                                 role="entity", authority_class="community", licence="cc-by-4.0",
                                 columns=list(rows[0]), sample_rows=rows, est_rows=20000, catalog="huggingface")]


def test_discovery_maps_shifted_features_to_same_day_columns():
    llm = LLMClient(Budget(100_000, 1, 10), LLMCallCache(":memory:"), AnswerLLM(), S)
    res = discover_sources(aqi_spec(), [OneAQITable()], llm, S, now=NOW)
    assert res.selected == ["hf:x/india-city-aqi"], res.rejected
    c = res.selected_candidates()[0]
    assert c.feature_map["next_day_aqi"] == "AQI" and c.feature_map["prev_day_aqi"] == "AQI"
    assert c.shifts["next_day_aqi"] == "lead:1:day" and c.shifts["prev_day_no2"] == "lag:1:day"
    assert c.time_key == "Date" and c.group_key == "City"
    note = {it.feature: it.note for it in res.feasibility}["prev_day_no2"]
    assert "NO2 1 day earlier" in note


def test_user_can_rename_features_and_the_target(monkeypatch):
    import dsagent.pipeline as pipeline
    from types import SimpleNamespace as NS
    fake = NS(selected_candidates=lambda: [NS(role="entity")], deliverable=True)
    monkeypatch.setattr(pipeline, "discover_sources", lambda spec, *a, **k: fake)  # stop after the edits
    job = Job(id="t", problem="p")
    job.spec = aqi_spec()
    monkeypatch.setattr(pipeline, "_llm", lambda job, settings: None)
    approve_spec(job, overrides={"prev_day_no2": {"name": "NO2"}, "__target__": {"name": "aqi"}},
                 drop_features=["prev_day_aqi"])
    assert job.spec.target.name == "aqi"
    assert [f.name for f in job.spec.features] == ["no2", "prev_day_pm25", "city"]
    with pytest.raises(ValueError):
        approve_spec(job, overrides={"no2": {"name": "aqi"}})
