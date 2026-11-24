"""End-to-end run for any problem text, from the command line.

    .venv/Scripts/python eval/run_pipeline.py "Predict the price of a laptop from its specifications"
    .venv/Scripts/python eval/run_pipeline.py "<problem>" --continue-on-review

Same code path as the web app (dsagent.pipeline): Stage 1 -> 2 -> 4 -> 5 -> 6 -> 7.
Stops at 'needs_review' unless --continue-on-review. Outputs go to outputs/<run id>/.
For the five validation examples at once, use eval/run_examples.py.
"""

from __future__ import annotations

import argparse
import sys
import warnings

from dsagent import pipeline

warnings.filterwarnings("ignore")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--continue-on-review", action="store_true",
                    help="experiments only: deliver provisional results despite open validation issues")
    args = ap.parse_args()

    job = pipeline.start_job(args.problem)
    s = job.spec
    print(f"Stage 1  target={s.target.name} ({s.target.unit}) task={s.task_type} region={s.region}")
    print(f"         features={s.feature_names()}")

    pipeline.approve_spec(job)
    d = job.discovery
    print(f"Stage 2  selected={d.selected}")
    for sid, why in d.rejected:
        print(f"         rejected {sid}: {why}")
    print(d.feasibility_markdown())
    if not d.deliverable:
        print(f"NOT DELIVERABLE: {d.blocking} (nothing is fabricated)")
        return 1

    pipeline.build(job, continue_on_review=args.continue_on_review)
    if job.status == "failed":
        print(f"FAILED: {job.error}")
        return 1
    q = job.validation.report
    print(f"Stage 5  status={q.status} valid={q.rows_valid} excluded={q.rows_excluded}")
    for c in q.critical:
        print(f"         critical: {c}")
    for w in q.warnings:
        print(f"         warning:  {w}")
    if job.status == "needs_review":
        print("STOPPED: validation needs review. Re-run with --continue-on-review to analyse anyway.")
        return 2

    rel = job.relevance
    print("Stage 7  columns:")
    for c in sorted(rel.columns, key=lambda c: -c.fused_score):
        print(f"         {c.column:32} {c.tier:9} {c.fused_score:.2f}  {c.reason[:80]}")
    print(f"         chosen={rel.chosen_strategy} {rel.metric} holdout={rel.holdout_scores}")
    print(f"done: {job.dataset.height} rows, outputs in {job.out_dir}  (LLM cost ${job.budget.cost_used:.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
