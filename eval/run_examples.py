"""Run the validation examples end to end through dsagent.pipeline (same code path as
the web app) and print / save a robustness summary.

    .venv/Scripts/python eval/run_examples.py            # all five
    .venv/Scripts/python eval/run_examples.py bank wine  # a subset

Builds continue past 'needs_review' so every example produces numbers; the review
status is reported alongside (the web app stops there unless the user continues).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from dsagent import pipeline

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent

EXAMPLES = {
    "delhi": "I want to predict house prices in Delhi",
    "laptops": "Predict the price of a laptop from its specifications",
    "bank": "Predict whether a bank client will subscribe to a term deposit after a marketing phone call",
    "bike": "Predict the number of bikes rented per day in a city bike-sharing system",
    "wine": "Predict the quality score of a wine from its physicochemical lab measurements",
    "hotel": "Predict whether a hotel booking will be cancelled, at the moment the booking is made",
    "student": "Predict a student's final grade for the school year, at the start of the school year",
}


def run(key: str) -> dict:
    t0 = time.time()
    job = pipeline.start_job(EXAMPLES[key])
    decisions = pipeline.approve_spec_as_operator(job)
    d = job.discovery
    row = {"example": key, "problem": job.problem, "target": job.spec.target.name, "task": job.spec.task_type,
           "n_features": len(job.spec.features), "operator_decisions": decisions,
           "selected": [s for s in d.selected if any(c.source_id == s and c.role == "entity" for c in d.candidates)],
           "rejected": [s for s, _ in d.rejected], "deliverable": d.deliverable}
    if not d.deliverable:
        return row | {"status": "not_deliverable", "blocking": d.blocking}
    pipeline.build(job, continue_on_review=True)
    if job.status == "failed":
        return row | {"status": "failed", "error": job.error}
    rel, q, r4 = job.relevance, job.validation.report, job.integration.report
    return row | {
        "status": "needs_review" if job.continued_despite_review else "passed",
        "critical": q.critical,
        "rows_in": sum(r4.rows_per_source.values()), "rows_out": job.dataset.height,
        "dedupe": {"exact": r4.dedupe.exact_removed, "near": r4.dedupe.near_removed,
                   "conflicts": len(r4.dedupe.target_conflicts)},
        "kept": [c.column for c in rel.columns if c.tier in ("high", "medium", "low")],
        "leakage": [(c.column, c.reason[:90]) for c in rel.columns if c.tier == "leakage"],
        "metadata": [c.column for c in rel.columns if c.tier == "metadata"],
        "metric": rel.metric, "holdout": rel.holdout_scores, "chosen": rel.chosen_strategy,
        "ai_review_missing": any(n.startswith("semantic check unavailable") for n in rel.notes),
        "recency": job.recency.model_dump() if job.recency else None,
        "cost_usd": round(job.budget.cost_used, 5), "runtime_s": round(time.time() - t0, 1),
    }


def main() -> int:
    keys = sys.argv[1:] or list(EXAMPLES)
    rows = []
    for k in keys:
        print(f"\n### {k}: {EXAMPLES[k]}")
        try:
            r = run(k)
        except Exception as exc:  # report, keep going with the other examples
            r = {"example": k, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
        rows.append(r)
        print(json.dumps(r, indent=2, default=str))
    out = HERE / "results" / f"examples_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
