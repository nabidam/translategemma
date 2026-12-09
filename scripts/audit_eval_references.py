#!/usr/bin/env python3
"""Audit a translation eval set for references that do not cover their source.

Writes, into ``--output-dir``:

* ``ref_quality.csv`` - per-row coverage features and flags
* ``partial_ids.txt`` - conservative partial-reference ids; exclude these from
  reference-based metrics (MetricX hybrid, COMET) or score them in QE mode
* ``suspect_ids.txt`` - partial ids plus high-ratio outliers, for review only
* ``ref_quality_summary.json`` - counts, per-domain bounds and the optional
  MetricX reference-as-candidate probe

The probe (``--metricx-sample N``) hands each sampled reference to MetricX as
the candidate. A complete, well-aligned reference must score near zero; a high
median means the corpus, not a system, is the thing being measured.

Usage:
    python scripts/audit_eval_references.py \
        --dataset data/eval_ru2fa_031226/data.jsonl \
        --output-dir data/eval_ru2fa_031226/ref_audit
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_references import (  # noqa: E402
    FEATURE_COLUMNS,
    audit_rows,
    ids_sha256,
    metricx_input_text,
    sanity_stats,
    sanity_verdict,
    write_ids,
)

logger = logging.getLogger("audit_references")


def load_frame(path: Path):
    import pandas as pd

    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        return pd.read_json(path, lines=True)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise SystemExit(f"Unsupported dataset format: {path.suffix}")


def resolve_id_column(frame, requested: str) -> str:
    if requested != "auto":
        if requested not in frame.columns:
            raise SystemExit(f"Id column {requested!r} not in dataset columns: {list(frame.columns)[:20]}")
        return requested
    for candidate in ("id", "sample_id", "segment_id"):
        if candidate in frame.columns:
            return candidate
    logger.warning("No id column found; falling back to the frame index. Output ids will be positional.")
    frame["_audit_id"] = [str(index) for index in range(len(frame))]
    return "_audit_id"


def score_reference_probe(frame, id_column: str, sample_size: int, seed: int,
                          model_id: str, tokenizer_id: str, max_length: int) -> dict:
    """Score sampled references as candidates, with and without the source.

    The reference-only variant is the documented "source not available" form
    (empty source), not a separate model.
    """
    try:
        import torch
        from metricx24.models import MT5ForRegression
        from transformers import AutoTokenizer
    except ImportError as error:  # pragma: no cover - host dependent
        raise SystemExit(
            "MetricX probe requested but the evaluation stack is not importable "
            f"({error}). Run it on the GPU host inside the eval image, or drop --metricx-sample."
        ) from error

    if sample_size >= len(frame):
        sample = frame
    else:
        sample = frame.sample(n=sample_size, random_state=seed)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    model = MT5ForRegression.from_pretrained(model_id, torch_dtype="auto")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def score(text: str) -> float:
        inputs = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_length, padding=False)
        inputs = {key: value[:, :-1].to(model.device) for key, value in inputs.items()}
        with torch.inference_mode():
            return float(model(**inputs, use_cache=False).predictions.item())

    hybrid, source_empty = [], []
    for _, row in sample.iterrows():
        source = row["source_text"]
        reference = row["target_text"]
        hybrid.append(score(metricx_input_text(source, reference, reference, "hybrid")))
        source_empty.append(score(metricx_input_text("", reference, reference, "hybrid")))

    return {
        "rows": len(sample),
        "sample_ids": sample[id_column].astype(str).tolist(),
        "hybrid": sanity_stats(hybrid),
        "source_empty": sanity_stats(source_empty),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", default=None,
                        help="Defaults to <dataset parent>/ref_audit.")
    parser.add_argument("--source-column", default="source_text")
    parser.add_argument("--target-column", default="target_text")
    parser.add_argument("--domain-column", default="domain")
    parser.add_argument("--id-column", default="auto", help="auto tries id, sample_id, segment_id.")
    parser.add_argument("--sent-ratio-low", type=float, default=0.6,
                        help="Flag rows whose reference has fewer than this fraction of the source sentences.")
    parser.add_argument("--char-ratio-loss", type=float, default=0.75,
                        help="A short reference is only excluded when its reference/source "
                             "character ratio is also below this (sentence counting is language dependent).")
    parser.add_argument("--mad-k", type=float, default=4.0,
                        help="Robust log char-ratio bounds: median +/- k * 1.4826 * MAD.")
    parser.add_argument("--min-domain-rows", type=int, default=30,
                        help="Domains smaller than this use pooled bounds.")
    parser.add_argument("--metricx-sample", type=int, default=0,
                        help="Score this many references as candidates (needs the GPU eval stack).")
    parser.add_argument("--metricx-model-id", default="google/metricx-24-hybrid-xl-v2p6-bfloat16")
    parser.add_argument("--metricx-tokenizer-id", default="google/mt5-xl")
    parser.add_argument("--metricx-max-length", type=int, default=1536)
    parser.add_argument("--max-median", type=float, default=1.5,
                        help="Probe gate: maximum acceptable median reference-as-candidate score.")
    parser.add_argument("--max-p95", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fail-if-partial-share-above", type=float, default=None,
                        help="Exit 2 when the partial share exceeds this fraction.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = Path(args.dataset)
    output_dir = Path(args.output_dir) if args.output_dir else dataset.parent / "ref_audit"

    import pandas as pd

    frame = load_frame(dataset)
    for column in (args.source_column, args.target_column):
        if column not in frame.columns:
            raise SystemExit(f"Column {column!r} not in dataset: {list(frame.columns)[:20]}")
    id_column = resolve_id_column(frame, args.id_column)

    flagged, bounds = audit_rows(
        frame.to_dict("records"),
        source_key=args.source_column,
        target_key=args.target_column,
        domain_key=args.domain_column,
        id_key=id_column,
        sent_ratio_low=args.sent_ratio_low,
        char_ratio_loss=args.char_ratio_loss,
        mad_k=args.mad_k,
        min_domain_rows=args.min_domain_rows,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(flagged)[FEATURE_COLUMNS]
    table.to_csv(output_dir / "ref_quality.csv", index=False)

    partial_ids = [record["sample_id"] for record in flagged if record["partial"]]
    suspect_ids = [record["sample_id"] for record in flagged if record["suspect"]]
    write_ids(output_dir / "partial_ids.txt", partial_ids)
    write_ids(output_dir / "suspect_ids.txt", suspect_ids)

    total = len(flagged)
    partial_count = len(partial_ids)
    summary = {
        "dataset": str(dataset),
        "rows": total,
        "partial_rows": partial_count,
        "partial_share": round(partial_count / total, 4) if total else None,
        "suspect_rows": len(suspect_ids),
        "short_ref_rows": sum(1 for record in flagged if record["flag_short_ref"]),
        "lossy_short_ref_rows": sum(1 for record in flagged if record["flag_short_ref_lossy"]),
        "char_low_rows": sum(1 for record in flagged if record["flag_char_low"]),
        "char_high_rows": sum(1 for record in flagged if record["flag_char_high"]),
        "empty_ref_rows": sum(1 for record in flagged if record["ref_empty"]),
        "no_terminal_rows": sum(1 for record in flagged if not record["ref_terminal"]),
        "settings": {
            "sent_ratio_low": args.sent_ratio_low,
            "char_ratio_loss": args.char_ratio_loss,
            "mad_k": args.mad_k,
            "min_domain_rows": args.min_domain_rows,
        },
        "bounds_log_char_ratio": {domain: list(pair) for domain, pair in bounds.items()},
        "partial_ids_sha256": ids_sha256(partial_ids),
        "per_domain": {},
    }
    for domain, group in table.groupby("domain"):
        summary["per_domain"][str(domain)] = {
            "rows": int(len(group)),
            "partial": int(group["partial"].sum()),
            "suspect": int(group["suspect"].sum()),
        }

    probe = None
    if args.metricx_sample:
        probe = score_reference_probe(
            frame, id_column, args.metricx_sample, args.seed,
            args.metricx_model_id, args.metricx_tokenizer_id, args.metricx_max_length,
        )
        ok, failures = sanity_verdict(probe["hybrid"], args.max_median, args.max_p95)
        probe["gate"] = {"passed": ok, "failures": failures,
                         "max_median": args.max_median, "max_p95": args.max_p95}
        summary["metricx_probe"] = probe

    summary_path = output_dir / "ref_quality_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")

    logger.info("%s: %d rows, %d partial (%.1f%%), %d suspect",
                dataset.name, total, partial_count,
                100 * (partial_count / total) if total else 0.0, len(suspect_ids))
    logger.info("short-ref %d (%d lossy), char-low %d, char-high %d, empty-ref %d",
                summary["short_ref_rows"], summary["lossy_short_ref_rows"],
                summary["char_low_rows"], summary["char_high_rows"],
                summary["empty_ref_rows"])
    for domain, values in sorted(summary["per_domain"].items(),
                                 key=lambda item: item[1]["partial"], reverse=True)[:10]:
        if values["partial"]:
            logger.info("  %-40s %4d rows, %3d partial", domain, values["rows"], values["partial"])
    if probe:
        gate = probe["gate"]
        logger.info("MetricX probe: median %.3f (<= %.2f), p95 %.3f (<= %.2f) -> %s",
                    probe["hybrid"]["median"] or float("nan"), args.max_median,
                    probe["hybrid"]["p95"] or float("nan"), args.max_p95,
                    "PASS" if gate["passed"] else "FAIL " + "; ".join(gate["failures"]))
        logger.info("  source-empty variant: median %.3f, p95 %.3f",
                    probe["source_empty"]["median"] or float("nan"),
                    probe["source_empty"]["p95"] or float("nan"))
    logger.info("Wrote %s", output_dir)

    if args.fail_if_partial_share_above is not None and total:
        if partial_count / total > args.fail_if_partial_share_above:
            logger.error("Partial share %.3f exceeds gate %.3f",
                         partial_count / total, args.fail_if_partial_share_above)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
