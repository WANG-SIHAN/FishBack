from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import EXPERIMENT_VERSION
from data import save_json
from run_llm_experiment import dedupe_records, read_jsonl
from summarize import build_summary, write_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Qwen3 experiment JSON/JSONL shards and rebuild summary.")
    parser.add_argument("--inputs", nargs="+", required=True, help="JSONL case files or final JSON payloads.")
    parser.add_argument("--target-pws", default="0.3,0.5,0.7,0.9")
    parser.add_argument("--output-dir", default="merged_results")
    return parser.parse_args()


def parse_targets(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def load_records(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "cases" in payload:
        return list(payload["cases"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Cannot read records from {path}")


def main() -> None:
    args = parse_args()
    records = []
    for item in args.inputs:
        records.extend(load_records(Path(item)))
    records = [r for r in dedupe_records(records) if r.get("experiment_version") == EXPERIMENT_VERSION]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json({"experiment_version": EXPERIMENT_VERSION, "cases": records}, out / "experiment_qwen3_results.json")
    summary = build_summary(records, parse_targets(args.target_pws))
    write_summary(summary, out / "experiment_qwen3_summary.json", out / "experiment_qwen3_summary.csv")
    print(f"Merged {len(records)} records into {out}")


if __name__ == "__main__":
    main()
