"""Convert a parallel CSV into TranslateGemma SFT/DPO JSONL with language codes.

Defaults match ``config.yaml`` (``id, domain, source_text, target_text`` plus
``src_lang``/``tgt_lang``) and the README data contract. The old
``english``/``farsi`` output is still available with ``--legacy-column-names``.

The same script converts one direction at a time. A mixed corpus is made by
converting each CSV with its own codes and concatenating the JSONL files, for
example::

    python prepare_data.py --input_csv en_fa.csv --skip_dpo
    python prepare_data.py --input_csv ru_fa.csv \
        --source-column ru --target-column fa \
        --source-lang ru --target-lang fa \
        --sft-output data/ru_fa.jsonl --skip_dpo
    cat data/en_fa.jsonl data/ru_fa.jsonl > data/mixed.jsonl

Every emitted row carries both codes, so training and evaluation never depend
on the config fallback (and never log one).
"""

import argparse
import os

import pandas as pd


def convert_csv_to_jsonl(
    input_csv: str,
    sft_output: str = "data/sft_farsi_science.jsonl",
    dpo_output: str | None = "data/dpo_farsi_science.jsonl",
    source_column: str = "en",
    target_column: str = "fa",
    source_lang: str = "en",
    target_lang: str = "fa",
    source_key: str = "source_text",
    target_key: str = "target_text",
    dpo_chosen_column: str = "farsi_chosen",
    dpo_rejected_column: str = "farsi_rejected",
    id_prefix: str | None = None,
    legacy_column_names: bool = False,
):
    """Convert a CSV with parallel columns into SFT (and optional DPO) JSONL.

    Required CSV columns are ``id``, ``domain``, ``source_column``, and
    ``target_column``. Output rows always carry ``src_lang``/``tgt_lang``.
    """
    print(f"Loading CSV from {input_csv}...")
    df = pd.read_csv(input_csv)
    required_cols = {"id", "domain", source_column, target_column}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"CSV missing required columns. Found: {df.columns}. Expected: {required_cols}"
        )
    df = df.dropna(subset=[source_column, target_column]).copy()
    if df.empty:
        raise ValueError(f"{input_csv} contains no complete {source_column}/{target_column} rows")
    if id_prefix:
        df["id"] = df["id"].astype(str).map(lambda value: f"{id_prefix}-{value}")
    print(
        f"Found {len(df)} valid {source_column}->{target_column} rows; "
        f"stamping src_lang={source_lang!r}, tgt_lang={target_lang!r}."
    )

    if legacy_column_names:
        source_key, target_key = "english", "farsi"
        dpo_chosen_column, dpo_rejected_column = "farsi_chosen", "farsi_rejected"

    sft_df = pd.DataFrame(
        {
            "id": df["id"],
            "domain": df["domain"],
            "source_text": df[source_column],
            "target_text": df[target_column],
            "src_lang": source_lang,
            "tgt_lang": target_lang,
        }
    )
    if legacy_column_names:
        sft_df = sft_df.rename(
            columns={"source_text": source_key, "target_text": target_key}
        )

    os.makedirs(os.path.dirname(sft_output) or ".", exist_ok=True)
    sft_df.to_json(sft_output, orient="records", lines=True, force_ascii=False)
    print(f"SFT dataset saved to {sft_output} ({len(sft_df)} rows).")

    if dpo_output is None:
        return

    # DPO scaffolding: chosen is the reference translation, rejected must be
    # replaced with real negatives before the RL stage is enabled.
    dpo_df = pd.DataFrame(
        {
            "id": df["id"],
            "domain": df["domain"],
            "source_text": df[source_column],
            "target_text": df[target_column],
            "src_lang": source_lang,
            "tgt_lang": target_lang,
            dpo_chosen_column: df[target_column],
            dpo_rejected_column: df[source_column].apply(
                lambda _: "[REQUIRES_REJECTED_TRANSLATION_GENERATION]"
            ),
        }
    )
    if legacy_column_names:
        dpo_df = dpo_df.rename(
            columns={"source_text": source_key, "target_text": target_key}
        )
    os.makedirs(os.path.dirname(dpo_output) or ".", exist_ok=True)
    dpo_df.to_json(dpo_output, orient="records", lines=True, force_ascii=False)
    print(f"DPO dataset scaffold saved to {dpo_output} ({len(dpo_df)} rows).")
    print(
        f"NOTE: populate {dpo_rejected_column!r} before enabling the DPO stage."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_csv",
        default="raw_scientific_translations.csv",
        help="CSV with id, domain, and the configured source/target columns.",
    )
    parser.add_argument(
        "--source-column", default="en", help="CSV column holding the source text."
    )
    parser.add_argument(
        "--target-column", default="fa", help="CSV column holding the target text."
    )
    parser.add_argument(
        "--source-lang", default="en", help="Language code stamped into src_lang."
    )
    parser.add_argument(
        "--target-lang", default="fa", help="Language code stamped into tgt_lang."
    )
    parser.add_argument(
        "--sft-output", default="data/sft_farsi_science.jsonl",
        help="Path to write the SFT JSONL.",
    )
    parser.add_argument(
        "--dpo-output", default="data/dpo_farsi_science.jsonl",
        help="Path to write the DPO JSONL scaffold.",
    )
    parser.add_argument(
        "--id-prefix", default=None,
        help="Prefix every id, e.g. 'ru' for a second corpus with colliding ids.",
    )
    parser.add_argument(
        "--legacy-column-names", action="store_true",
        help="Write english/farsi instead of source_text/target_text.",
    )
    parser.add_argument(
        "--skip-dpo", action="store_true",
        help="Write only the SFT JSONL. Use this for a held-out test CSV.",
    )
    args = parser.parse_args()

    convert_csv_to_jsonl(
        input_csv=args.input_csv,
        sft_output=args.sft_output,
        dpo_output=None if args.skip_dpo else args.dpo_output,
        source_column=args.source_column,
        target_column=args.target_column,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
        id_prefix=args.id_prefix,
        legacy_column_names=args.legacy_column_names,
    )


if __name__ == "__main__":
    main()
