from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import DEFAULT_TARGET_PWS, EXPERIMENT_VERSION, HERE, parse_float_csv
from data import save_json
from run_experiment import dedupe_records, read_jsonl
from summarize import build_summary, write_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge experiment_2_final JSONL shards.")
    parser.add_argument(
        "--inputs",
        required=True,
        help="Comma-separated JSONL files or result directories containing experiment_2_final_cases.jsonl.",
    )
    parser.add_argument("--target-pws", default=",".join(str(x) for x in DEFAULT_TARGET_PWS))
    parser.add_argument("--output-dir", default="results_merged")
    return parser.parse_args()


def resolve_input(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = HERE / path
    if path.is_dir():
        path = path / "experiment_2_final_cases.jsonl"
    return path


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = HERE / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    input_paths = [resolve_input(x.strip()) for x in args.inputs.split(",") if x.strip()]
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(path)
        records.extend(read_jsonl(path))
    all_records = dedupe_records(records)
    records = [r for r in all_records if r.get("experiment_version") == EXPERIMENT_VERSION]
    if len(records) != len(all_records):
        print(f"Ignoring {len(all_records) - len(records)} stale records from earlier experiment versions.")
    target_pws = parse_float_csv(args.target_pws)

    final_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "merged_from": [str(p) for p in input_paths],
        "cases": records,
    }
    save_json(final_payload, output_dir / "experiment_2_final_results.json")
    summary = build_summary(records, target_pws)
    write_summary(
        summary,
        output_dir / "experiment_2_final_summary.json",
        output_dir / "experiment_2_final_summary.csv",
    )
    with (output_dir / "experiment_2_final_cases.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Merged {len(records)} cases into {output_dir}")


if __name__ == "__main__":
    main()
