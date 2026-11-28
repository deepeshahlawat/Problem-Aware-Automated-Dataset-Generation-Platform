"""Regression tests for problems typed live (not one of the registered examples).

Found 2026-11-28: for "predict whether a patient has diabetes from their medical
measurements" the Hub was searched for 'patient has', 'has diabete' and 'diabete their'
(zero hits), the web pipeline never used the live catalog at all, and once it did, a
hospital-readmission table was accepted because 'diabetesMed' was matched to 'has_diabetes'.
"""

import io
from datetime import datetime, timezone

import polars as pl

from dsagent.config import Settings
from dsagent.llm import Budget, LLMCallCache, LLMClient
from dsagent.llm.client import BackendResult
from dsagent.schemas.source import SourceDescriptor
from dsagent.schemas.spec import DatasetSpec, Feature
from dsagent.stages.acquisition.huggingface import fetch_hf_table
from dsagent.stages.discovery import discover_sources
from dsagent.stages.discovery.catalogs import search_queries
from dsagent.stages.discovery.matching import ColumnMatches, TargetVerdict

S = Settings()
NOW = datetime(2026, 11, 28, tzinfo=timezone.utc)


def F(name, dtype="float", required=True):
    return Feature(name=name, dtype=dtype, description=name.replace("_", " "), required=required)


def diabetes_spec():
    return DatasetSpec(problem_text="Predict whether a patient has diabetes from their medical measurements",
                       task_type="classification", target=F("has_diabetes", "bool"),
                       features=[F("glucose"), F("bmi"), F("age"), F("insulin")])


def test_queries_skip_filler_words_and_lead_with_the_target():
    q = search_queries(diabetes_spec())
    assert q[0] == "diabetes"
    assert not any(w in x.split() for x in q for w in ("has", "their", "whether"))


def test_queries_ignore_units_and_generic_adjectives():
    spec = DatasetSpec(problem_text="Predict the price of a used car from its features", task_type="regression",
                       target=F("price_inr"), features=[F("km_driven")])
    q = search_queries(spec)
    assert "inr" not in q and "used" not in q and "used car" in q


class VerdictLLM:
    """Answers column matching by name and the target check with a fixed verdict."""

    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def call(self, *, model, system, user, schema, max_tokens):
        self.calls.append(schema.__name__)
        if schema is TargetVerdict:
            out = TargetVerdict(verdict=self.verdict, reason="test")
        else:
            out = ColumnMatches(matches=[])
        return BackendResult(out, "", model, 100, 20, "stop", 0.0001)


class OneSource:
    name = "huggingface"
    warnings: list = []

    def find(self, spec):
        rows = [{"has_diabetes": i % 2, "glucose": 90 + i, "bmi": 25.0, "age": 40, "insulin": 10} for i in range(300)]
        return [SourceDescriptor(source_id="hf:someone/diabetes", title="someone/diabetes", url="u", kind="open_repo",
                                 role="entity", authority_class="community", licence="cc-by-4.0",
                                 columns=list(rows[0]), sample_rows=rows, est_rows=300, catalog="huggingface")]


def _discover(verdict):
    backend = VerdictLLM(verdict)
    llm = LLMClient(Budget(100_000, 1, 10), LLMCallCache(":memory:"), backend, S)
    return discover_sources(diabetes_spec(), [OneSource()], llm, S, now=NOW), backend


def test_live_source_with_a_lookalike_target_is_rejected():
    res, backend = _discover("related")
    assert res.selected == [] and "TargetVerdict" in backend.calls
    assert any("is not the target" in why for _, why in res.rejected)


def test_live_source_with_the_exact_target_is_kept():
    res, _ = _discover("same")
    assert res.selected == ["hf:someone/diabetes"] and res.deliverable


class FakeHTTP:
    def __init__(self, parquet_bytes):
        self.urls = []
        self.parquet = parquet_bytes

    def get(self, url):
        self.urls.append(url)
        if "/splits" in url:
            payload = {"splits": [{"config": "default", "split": "train"}]}
        elif "/parquet?" in url:
            payload = {"parquet_files": [{"config": "default", "split": "train", "url": "https://x/0000.parquet",
                                          "size": len(self.parquet)}]}
        else:
            return type("R", (), {"status_code": 200, "content": self.parquet})()
        return type("R", (), {"status_code": 200, "json": lambda self, p=payload: p})()


def test_hf_download_is_text_cached_and_budgeted(tmp_path):
    buf = io.BytesIO()
    pl.DataFrame({"glucose": [90, 120], "outcome": [0, 1], "tags": [["a"], ["b"]]}).write_parquet(buf)
    http = FakeHTTP(buf.getvalue())
    budget = Budget(1, 1, pages_max=10)
    df = fetch_hf_table("someone/diabetes", tmp_path, budget=budget, http_client=http)
    assert df.columns == ["glucose", "outcome"]  # nested 'tags' dropped
    assert df.schema["glucose"] == pl.Utf8 and df["outcome"].to_list() == ["0", "1"]
    assert budget.pages_used == 3
    again = fetch_hf_table("someone/diabetes", tmp_path, budget=budget, http_client=None)  # served from disk
    assert again.equals(df) and budget.pages_used == 3


def test_hub_hits_drop_text_only_and_put_tables_first():
    from dsagent.stages.discovery.catalogs import rank_hits
    hits = [{"id": "abstracts", "downloads": 900, "tags": ["modality:text"]},
            {"id": "untagged", "downloads": 500, "tags": []},
            {"id": "table", "downloads": 10, "tags": ["modality:tabular", "modality:text"]}]
    assert [h["id"] for h in rank_hits(hits)] == ["table", "untagged"]


def test_numeric_yes_no_values_parse():
    from dsagent.stages.integration.normalise import parse_bool
    assert [parse_bool(v) for v in ("1.0", "0.0", "1", "Yes", "2.0", "Female")] == [True, False, True, True, None, None]


def test_bool_feature_holding_words_becomes_a_category():
    from dsagent.schemas.source import SourceCandidate
    from dsagent.stages.integration.union import SourceTable, reconcile_dtypes
    spec = DatasetSpec(problem_text="p", task_type="classification", target=F("has_diabetes", "bool"),
                       features=[F("sex", "bool"), F("age")])
    cand = SourceCandidate(source_id="s", url="u", kind="file", role="entity", covers_features=["sex"],
                           feature_map={"has_diabetes": "y", "sex": "gender"}, robots_allowed=True, trust_score=0.6)
    df = pl.DataFrame({"y": ["0.0", "1.0"], "gender": ["Male", "Female"]})
    fixed, notes = reconcile_dtypes(spec, [SourceTable(cand, df)])
    assert {f.name: f.dtype for f in fixed.features}["sex"] == "category"
    assert fixed.target.dtype == "bool"  # 0.0 / 1.0 are yes/no values


def test_rows_differing_only_in_a_source_specific_column_are_not_duplicates():
    from dsagent.config import IntegrationConfig
    from dsagent.stages.integration.dedupe import dedupe
    n = 50  # a survey: few spec columns, many own columns
    t = pl.DataFrame({
        "_row_ref": [f"r{i}" for i in range(n + 1)], "_source_id": ["survey"] * n + ["clinic"],
        "_source_trust": [0.6] * (n + 1),
        "has_diabetes": [True] * (n + 1), "age": [40.0] * (n + 1),
        "x_smoker": [str(i % 2) for i in range(n)] + [None],
        "x_income": [str(i) for i in range(n)] + [None],
        "x_clinic_code": [None] * n + ["A"],
    })
    out, rep = dedupe(t, ["has_diabetes", "age"], "has_diabetes", IntegrationConfig())
    assert out.height == n + 1 and rep.exact_removed == 0 and rep.near_removed == 0


class TwoSources:
    name = "huggingface"
    warnings: list = []

    def find(self, spec):
        def src(sid, n, target_vals):
            rows = [{"has_diabetes": target_vals[i % len(target_vals)], "glucose": 90 + i, "bmi": 25.0, "age": 40,
                     "insulin": 10} for i in range(n)]
            return SourceDescriptor(source_id=sid, title=sid, url="u", kind="open_repo", role="entity",
                                    authority_class="community", licence="cc-by-4.0", columns=list(rows[0]),
                                    sample_rows=rows, est_rows=n, catalog="huggingface")
        return [src("hf:small", 300, [0, 1]), src("hf:big", 5000, [0, 1]), src("hf:scale", 900, [0, 1, 2, 3, 4])]


def test_only_one_live_dataset_is_used_and_misfit_targets_are_rejected():
    llm = LLMClient(Budget(100_000, 1, 10), LLMCallCache(":memory:"), VerdictLLM("same"), S)
    res = discover_sources(diabetes_spec(), [TwoSources()], llm, S, now=NOW)
    assert res.selected == ["hf:big"]  # larger of two equally trusted datasets, used alone
    why = dict(res.rejected)
    assert "not merged" in why["hf:small"]
    assert "but the question is yes/no" in why["hf:scale"]


def test_yes_no_question_names_and_spec_contradictions():
    from types import SimpleNamespace as NS
    from dsagent.stages.discovery import is_yes_no_question
    from dsagent.stages.requirement import _contradiction
    assert is_yes_no_question("has_heart_disease") and is_yes_no_question("will_default")
    assert not is_yes_no_question("house_price_inr")
    loan = NS(task_type="classification", target=NS(name="annual_income_usd", dtype="float", unit="USD"))
    assert "measured amount" in _contradiction(loan)
    ok = NS(task_type="classification", target=NS(name="will_default", dtype="bool", unit=None))
    assert _contradiction(ok) is None


def test_place_aliases_and_place_columns():
    from dsagent.stages.discovery import place_columns, place_names
    assert place_names("Bangalore, Karnataka, India") == {"bangalore", "bengaluru"}
    assert place_columns(["BHK", "City", "Area Locality", "Rent"]) == ["City", "Area Locality"]
