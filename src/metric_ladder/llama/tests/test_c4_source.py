from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from data import iter_c4_local_source, resolve_c4_address  # noqa: E402
from run_llama_with_c4 import prepare_argv  # noqa: E402


class C4SourceTest(unittest.TestCase):
    def test_local_gzip_shards_use_lexicographic_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = {
                "c4-validation.00001.json.gz": {"text": "second"},
                "c4-validation.00000.json.gz": {"text": "first"},
            }
            for name, record in records.items():
                with gzip.open(root / name, "wt", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")

            self.assertEqual(
                list(iter_c4_local_source(root)),
                ["first", "second"],
            )
            stream, description = resolve_c4_address(
                str(root),
                dataset_config="en",
                split="validation",
                num_shards=8,
                start_shard=0,
                shard_cache_dir=None,
                retries=1,
                timeout=1,
            )
            self.assertEqual(list(stream), ["first", "second"])
            self.assertIn("files=2", description)
            self.assertIn("order=lexicographic", description)

    def test_combined_runner_injects_strict_build_and_resume(self) -> None:
        args = prepare_argv(
            [
                "--c4-address",
                "/data/c4",
                "--model-name",
                "/models/llama",
            ]
        )
        self.assertIn("--build-contexts-if-missing", args)
        self.assertIn("--resume", args)
        self.assertIn("--context-cache-dir", args)
        self.assertIn("--output-dir", args)

    def test_model_path_can_come_from_environment(self) -> None:
        old_value = os.environ.get("LLAMA_MODEL_PATH")
        os.environ["LLAMA_MODEL_PATH"] = "/models/from_env"
        try:
            args = prepare_argv(["--c4-address", "allenai/c4"])
        finally:
            if old_value is None:
                os.environ.pop("LLAMA_MODEL_PATH", None)
            else:
                os.environ["LLAMA_MODEL_PATH"] = old_value
        model_index = args.index("--model-name")
        self.assertEqual(args[model_index + 1], "/models/from_env")


if __name__ == "__main__":
    unittest.main()
