"""Standard scorecard: naive pipeline (A) vs ours (B) on every validation example.

    .venv/Scripts/python eval/run_scorecard.py               # all five, 5 repeats
    .venv/Scripts/python eval/run_scorecard.py wine --repeats 2

Three numbers per pipeline (docs/SCORECARD.md explains the protocol):
  1. Deployable skill  % of a naive guess's error removed, on genuinely unseen rows,
                       with leak columns unavailable at prediction time.
                       regression: 1 - MAE_model / MAE_median-guess
                       classification: 1 - Brier_model / Brier_base-rate-guess
  2. Honesty gap       reported skill - deployable skill (how much a pipeline overstates itself)
  3. Column economy    columns used / columns collected

Pipelines (same parsing, same LightGBM, same unweighted training; only the dataset differs):
  A  naive: every collected column, duplicates kept, no validation
  B  ours:  the delivered dataset (dedupe, validation, leak/ID exclusion, selected columns)

Fairness rules:
  * Leak columns blanked in the deployable test are those DOCUMENTED for each dataset
    (KNOWN_LEAKS), not the ones our system detected, so we don't grade with our own key.
  * One shared test set per repeat: rows of the delivered dataset, minus any row whose exact
    copy is in either training set ("unseen" really means unseen).
  * "Reported" = what the pipeline would claim from its own random 80/20 split.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from dsagent import pipeline
from dsagent.config import get_settings
from dsagent.schemas.spec import DatasetSpec
from dsagent.stages.integration.union import union_sources
from dsagent.stages.relevance.modeling import cat_indices, fit_encoder, make_model, take, target_array
from dsagent.text import norm

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
ROOT = HERE.parent

EXAMPLES = {
    "delhi": "I want to predict house prices in Delhi",
    "laptops": "Predict the price of a laptop from its specifications",
    "bank": "Predict whether a bank client will subscribe to a term deposit after a marketing phone call",
    "bike": "Predict the number of bikes rented per day in a city bike-sharing system",
    "wine": "Predict the quality score of a wine from its physicochemical lab measurements",
    "hotel": "Predict whether a hotel booking will be cancelled, at the moment the booking is made",
    "student": "Predict a student's final grade for the school year, at the start of the school year",
}
# Ground truth from each dataset's own documentation / definition (source column names).
KNOWN_LEAKS = {
    "delhi": {"Per_Sqft": "price per square foot = Price / Area"},
    "laptops": {},
    "bank": {"duration": "length of the call: only known once the call ends, when the outcome is known"},
    "bike": {"casual": "cnt = casual + registered (dataset readme)",
             "registered": "cnt = casual + registered (dataset readme)"},
    "wine": {},
    "hotel": {"reservation_status": "dataset dictionary: Canceled / Check-Out / No-Show, i.e. the outcome itself",
              "reservation_status_date": "dataset dictionary: date the last status was set, after the outcome"},
    "student": {"G1": "first-period grade of the same year: not available at the start of the year",
                "G2": "second-period grade of the same year: not available at the start of the year"},
}
# Hazard suite (headline) vs controls (no documented hazard), selected by this rule:
# a dataset enters the hazard suite only if a leak / duplicate / prediction-time hazard is
# documented independently of this project (data dictionary, readme, paper).
HAZARD_SUITE = ["delhi", "bank", "bike", "hotel", "student"]
CONTROLS = ["laptops", "wine"]


def leak_columns(table: pl.DataFrame, lineage: dict[str, list[str]], leaks: dict[str, str]) -> list[str]:
    """Columns of `table` that carry a documented leak (mapped feature or x_ extra)."""
    want = {norm(c) for c in leaks}
    out = []
    for c in table.columns:
        if c.startswith("_"):
            continue
        src_cols = {norm(x.split(".", 1)[1]) for x in lineage.get(c, []) if "." in x}
        if (c.startswith("x_") and norm(c[2:]) in want) or (src_cols & want):
            out.append(c)
    return out


def content_keys(df: pl.DataFrame) -> list[tuple]:
    cols = [c for c in df.columns if not c.startswith("_")]
    return [tuple(r) for r in df.select(cols).rows()]


def skill(spec: DatasetSpec, model, X: np.ndarray, y: np.ndarray, y_train: np.ndarray) -> dict:
    if spec.task_type == "classification":
        p = model.predict_proba(X)
        k = p.shape[1]
        onehot = np.eye(k)[y]
        brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
        prior = np.bincount(y_train, minlength=k) / len(y_train)
        brier0 = float(np.mean(np.sum((prior - onehot) ** 2, axis=1)))
        from sklearn.metrics import roc_auc_score
        native = float(roc_auc_score(y, p[:, 1])) if k == 2 and len(np.unique(y)) == 2 else float("nan")
        return {"skill": 1 - brier / brier0, "native": native, "native_name": "AUC", "error": brier, "error_name": "Brier"}
    pred = model.predict(X)
    mae = float(np.mean(np.abs(pred - y)))
    mae0 = float(np.mean(np.abs(np.median(y_train) - y)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum((y - pred) ** 2)) / ss if ss else float("nan")
    return {"skill": 1 - mae / mae0, "native": r2, "native_name": "R2", "error": mae, "error_name": "MAE"}


def fit_eval(spec, params, seed, train: pl.DataFrame, test: pl.DataFrame, cols: list[str],
             blank: list[str] | None = None, classes=None) -> dict:
    y_tr, classes = target_array(train, spec, classes)
    y_te, _ = target_array(test, spec, classes)
    if spec.task_type == "classification":
        keep_te = y_te >= 0  # a class never seen in training can't be scored
        test, y_te = take(test, np.where(keep_te)[0]), y_te[keep_te]
    enc = fit_encoder(train, cols)
    Xtr = enc.transform(train, cols)
    if blank:
        test = test.with_columns([pl.lit(None).cast(test[c].dtype).alias(c) for c in blank if c in test.columns])
    Xte = enc.transform(test, cols)
    m = make_model(spec, params, seed)
    m.fit(Xtr, y_tr, categorical_feature=cat_indices(enc, cols) or "auto")
    return skill(spec, m, Xte, y_te, y_tr)


def split(n: int, seed: int, share: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    k = int(round(n * share))
    return np.sort(idx[k:]), np.sort(idx[:k])


def score_example(key: str, repeats: int) -> dict:
    settings = get_settings()
    params = settings.relevance.lgbm_params
    job = pipeline.start_job(EXAMPLES[key])
    decisions = pipeline.approve_spec_as_operator(job)
    pipeline.build(job, continue_on_review=True)
    if job.status == "failed":
        raise RuntimeError(job.error)
    spec = job.integration.spec
    t = spec.target.name
    lineage = job.integration.report.lineage

    # A: naive = same parsing (union of the same files), all columns, duplicates kept, no validation
    naive, _ = union_sources(spec, pipeline._entity_tables(job, settings), settings.integration)
    naive = naive.filter(pl.col(t).is_not_null())
    naive_cols = [c for c in naive.columns if not c.startswith("_") and c != t]
    # B: ours = delivered rows (deduped + validated) and the selected columns
    ours = job.validation.table.filter(pl.col(t).is_not_null())
    ours_cols = [c for c in job.relevance.selected_columns if c in ours.columns]

    leaks_naive = leak_columns(naive, lineage, KNOWN_LEAKS[key])
    leaks_ours = [c for c in ours_cols if c in leak_columns(ours, lineage, KNOWN_LEAKS[key])]

    runs = []
    for seed in range(repeats):
        # Reported scores: each pipeline's own random split of its own data.
        a_tr, a_te = split(naive.height, seed)
        b_tr, b_te = split(ours.height, seed)
        rep_a = fit_eval(spec, params, seed, take(naive, a_tr), take(naive, a_te), naive_cols)
        rep_b = fit_eval(spec, params, seed, take(ours, b_tr), take(ours, b_te), ours_cols)

        # Deployable: one shared unseen test set = ours' test rows; neither training set may
        # contain an exact copy of a test row; documented leak columns are blanked.
        test = take(ours, b_te)
        test_refs = set(test["_row_ref"].to_list())
        naive_by_ref = naive.filter(pl.col("_row_ref").is_in(list(test_refs)))
        test_keys = set(content_keys(naive_by_ref.select([c for c in naive.columns])))
        tr_a = naive.filter(~pl.col("_row_ref").is_in(list(test_refs)))
        keep = [k not in test_keys for k in content_keys(tr_a)]
        tr_a = tr_a.filter(pl.Series(keep))
        tr_b = take(ours, b_tr)
        test_naive = naive.filter(pl.col("_row_ref").is_in(list(test_refs)))
        dep_a = fit_eval(spec, params, seed, tr_a, test_naive, naive_cols, blank=leaks_naive)
        dep_b = fit_eval(spec, params, seed, tr_b, test, ours_cols, blank=leaks_ours)
        runs.append({"seed": seed, "reported_A": rep_a, "reported_B": rep_b, "deployable_A": dep_a,
                     "deployable_B": dep_b, "test_rows": test.height,
                     "naive_train_copies_removed": int(len(keep) - sum(keep))})

    def agg(k: str, field: str = "skill") -> dict:
        vals = [r[k][field] for r in runs if r[k][field] == r[k][field]]
        return {"mean": round(statistics.mean(vals), 4) if vals else None,
                "sd": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0}

    res = {
        "example": key, "task": spec.task_type, "target": t, "repeats": repeats, "operator_decisions": decisions,
        "rows": {"naive": naive.height, "ours": ours.height},
        "columns": {"naive": len(naive_cols), "ours": len(ours_cols)},
        "column_economy": round(len(ours_cols) / max(len(naive_cols), 1), 3),
        "documented_leaks": KNOWN_LEAKS[key], "leak_columns_in_naive": leaks_naive, "leak_columns_in_ours": leaks_ours,
        "deployable_skill": {"A": agg("deployable_A"), "B": agg("deployable_B")},
        "reported_skill": {"A": agg("reported_A"), "B": agg("reported_B")},
        "native": {"name": runs[0]["deployable_B"]["native_name"],
                   "deployable_A": agg("deployable_A", "native"), "deployable_B": agg("deployable_B", "native"),
                   "reported_A": agg("reported_A", "native"), "reported_B": agg("reported_B", "native")},
        "error": {"name": runs[0]["deployable_B"]["error_name"],
                  "deployable_A": agg("deployable_A", "error"), "deployable_B": agg("deployable_B", "error")},
        "runs": runs,
    }
    for p in ("A", "B"):
        res.setdefault("honesty_gap", {})[p] = round(res["reported_skill"][p]["mean"] - res["deployable_skill"][p]["mean"], 4)
    res["validation_status"] = "needs_review" if job.continued_despite_review else "passed"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("examples", nargs="*")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    keys = args.examples or (HAZARD_SUITE + CONTROLS)
    results = []
    for k in keys:
        print(f"### {k}", flush=True)
        r = score_example(k, args.repeats)
        results.append(r)
        d, g = r["deployable_skill"], r["honesty_gap"]
        print(f"  deployable skill  A {d['A']['mean']:.1%} ± {d['A']['sd']:.1%}   B {d['B']['mean']:.1%} ± {d['B']['sd']:.1%}")
        print(f"  honesty gap       A {g['A']:+.1%}   B {g['B']:+.1%}")
        print(f"  columns           A {r['columns']['naive']}   B {r['columns']['ours']}  (economy {r['column_economy']:.0%})")
        print(f"  leak cols naive={r['leak_columns_in_naive']} ours={r['leak_columns_in_ours']}", flush=True)
    out = HERE / "results" / f"scorecard_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
