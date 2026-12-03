"""Validate an SFT JSONL corpus without transformers, torch, or a GPU.

Checks the schema train.py requires (source/target columns), that every row's
language codes are usable, and reports the direction mix. Metadata columns
(``id``/``domain``) are reported when absent but are not fatal: tokenization
never reads them, while ``split_dataset.py`` groups by ``id`` and the test-split
preflight reads ``domain``. This is the dev-box preflight: ``train.py --dry-run``
loads the tokenizer and therefore cannot run here.

    python scripts/validate_sft_data.py --config config.yaml
    python scripts/validate_sft_data.py --config config.yaml \
        --dataset data/splits/test.jsonl --fail-on-fallback --json
    python scripts/validate_sft_data.py --config config.yaml --render-pairs

``--render-pairs`` additionally renders one dummy message per distinct pair
through the checkpoint's chat template; it needs ``transformers`` and the
tokenizer files, so it runs on the training host, not on this dev box.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# The project modules live in the repository root, not in scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from language_pairs import (  # noqa: E402
    MAX_FALLBACK_LINES_LOGGED,
    audit_jsonl,
    language_columns,
)


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _iter_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error


def check_required_text_columns(path, data_cfg, max_reported=10):
    """Return schema findings for the text columns train.py reads.

    ``source_column``/``target_column`` are the only columns tokenization
    requires. ``id``/``domain`` are reported as metadata findings: the splitter
    groups documents by ``id`` and the evaluation preflight reads ``domain``,
    but a corpus that already has its splits can omit both.
    """
    required = [data_cfg["source_column"], data_cfg["target_column"]]
    metadata = [data_cfg["id_column"], data_cfg["domain_column"]]
    findings = {
        "rows": 0,
        "missing_columns": [],
        "blank_values": [],
        "missing_metadata_columns": [],
    }
    for line_number, record in _iter_jsonl(path):
        findings["rows"] += 1
        for column in required:
            if column not in record:
                findings["missing_columns"].append(
                    {"line": line_number, "column": column}
                )
            elif not str(record[column]).strip():
                if len(findings["blank_values"]) < max_reported:
                    findings["blank_values"].append(
                        {"line": line_number, "column": column}
                    )
        for column in metadata:
            if column not in record and len(findings["missing_metadata_columns"]) < max_reported:
                findings["missing_metadata_columns"].append(
                    {"line": line_number, "column": column}
                )
    return findings


def _render_pairs(config, pairs):
    try:
        from transformers import AutoProcessor
    except ImportError as error:  # pragma: no cover - dev box has no transformers
        raise SystemExit(
            "--render-pairs needs transformers and the tokenizer files; run it on "
            "the training host."
        ) from error
    from prompting import validate_renderable_language_pairs

    processor = AutoProcessor.from_pretrained(
        config["model"]["base_model_id"], use_fast=True, fix_mistral_regex=False
    )
    validate_renderable_language_pairs(processor, pairs)


def build_report(config, dataset_path, strict_fallback=False, render_pairs=False):
    data_cfg = config["data"]
    if strict_fallback:
        data_cfg = dict(data_cfg, allow_config_language_fallback=False)
    source_column, target_column = language_columns(data_cfg)
    audit = audit_jsonl(
        dataset_path,
        data_cfg,
        max_recorded=MAX_FALLBACK_LINES_LOGGED,
    )
    schema = check_required_text_columns(dataset_path, data_cfg)
    if render_pairs and audit.pair_counts:
        _render_pairs(config, audit.pair_counts)
    report = {
        "dataset": str(dataset_path),
        "rows": audit.rows,
        "language_columns": [source_column, target_column],
        "directions": {
            f"{source}->{target}": count
            for (source, target), count in audit.pair_counts.most_common()
        },
        "language_fallback": {
            "enabled": bool(data_cfg.get("allow_config_language_fallback", True)),
            "rows": audit.fallback_rows,
            "first_lines": audit.fallback_lines,
            "fallback_pair": [
                audit.fallback_source_lang,
                audit.fallback_target_lang,
            ],
        },
        "schema": schema,
        "ok": audit.fallback_rows == 0 and not schema["missing_columns"] and not schema["blank_values"],
    }
    return report


def _print_human(report):
    print(f"Dataset: {report['dataset']}")
    print(f"Rows: {report['rows']}")
    print("Directions:")
    for pair, count in report["directions"].items():
        print(f"  {pair}: {count}")
    fallback = report["language_fallback"]
    if fallback["rows"]:
        print(
            f"WARNING: {fallback['rows']} row(s) used the config fallback "
            f"{fallback['fallback_pair'][0]}->{fallback['fallback_pair'][1]}; "
            f"first lines: {fallback['first_lines']}"
        )
    else:
        print(f"Language codes present on every row ({report['language_columns'][0]}/{report['language_columns'][1]}).")
    schema = report["schema"]
    if schema["missing_columns"]:
        print(f"ERROR: {len(schema['missing_columns'])} missing column value(s), e.g. {schema['missing_columns'][:5]}")
    if schema["blank_values"]:
        print(f"ERROR: blank required value(s), e.g. {schema['blank_values'][:5]}")
    if schema["missing_metadata_columns"]:
        columns = sorted({entry["column"] for entry in schema["missing_metadata_columns"]})
        print(
            f"NOTE: rows lack metadata column(s) {columns}. Training reads only "
            "the source and target text columns, but split_dataset.py groups by "
            "the id column and the test-split preflight reads the domain column."
        )
    if report["ok"]:
        print("OK")
    elif not schema["missing_columns"] and not schema["blank_values"]:
        print(
            "OK with language-fallback warnings; pass --fail-on-fallback "
            "to make them fatal."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--dataset",
        default=None,
        help="JSONL to validate. Defaults to data.train_sft_dataset_path.",
    )
    parser.add_argument(
        "--fail-on-fallback",
        action="store_true",
        help="Treat any row that needs the config language fallback as an error.",
    )
    parser.add_argument(
        "--render-pairs",
        action="store_true",
        help="Render one dummy message per pair through the chat template (needs transformers).",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset_path = args.dataset or config["data"]["train_sft_dataset_path"]
    try:
        report = build_report(
            config,
            dataset_path,
            strict_fallback=args.fail_on_fallback,
            render_pairs=args.render_pairs,
        )
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_human(report)
    schema_ok = (
        not report["schema"]["missing_columns"]
        and not report["schema"]["blank_values"]
    )
    fallback_ok = (
        not args.fail_on_fallback or report["language_fallback"]["rows"] == 0
    )
    raise SystemExit(0 if schema_ok and fallback_ok else 1)


if __name__ == "__main__":
    main()
