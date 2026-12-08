from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from diagnose_admission import analyze_main  # noqa: E402
from frozen_covector import FrozenJacobianCovector  # noqa: E402
from ladder_stats import (  # noqa: E402
    build_admission_audit_rows,
    build_offtarget_rows,
    build_pertarget_rows,
    write_ladder_outputs,
)


class ToyTail:
    def __init__(self, transform: torch.Tensor, lm_head: torch.nn.Linear):
        self.transform = transform
        self.lm_head = lm_head

    def forward(self, h: torch.Tensor, *, grad: bool = False):
        z = self.transform @ h
        logits = self.lm_head(z).float()
        if grad:
            return logits, z.float()
        return logits.detach(), z.detach().float()


def exact_hit(kl: float) -> dict:
    return {
        "target_error": 0.0,
        "kl_offtarget": float(kl),
    }


def successful_record() -> dict:
    targets = ("0.3", "0.5", "0.7", "0.9")
    return {
        "experiment_version": "test",
        "case_key": "llama|verb_third|L8|C0",
        "model_key": "llama",
        "concept": "verb_third",
        "layer": 8,
        "context_id": 0,
        "status": "success",
        "target_hit_tolerance": 1e-3,
        "base_sanity_passed": True,
        "frozen_covector_sanity": {
            "admission_policy": "record_only",
            "admitted": True,
            "cosine": 0.98,
            "cosine_threshold": 0.99,
            "pw": 1e-4,
        },
        "target_hits": {
            "ours": {target: exact_hit(1.0) for target in targets},
            "euclidean": {target: exact_hit(2.0) for target in targets},
            "output_fisher": {"0.3": exact_hit(3.0)},
        },
    }


class FrozenCovectorTest(unittest.TestCase):
    def test_same_point_chain_rule_matches(self) -> None:
        torch.manual_seed(7)
        dimension = 5
        vocabulary = 8
        transform = torch.randn(dimension, dimension, dtype=torch.float32)
        lm_head = torch.nn.Linear(dimension, vocabulary, bias=False, dtype=torch.float32)
        tail = ToyTail(transform, lm_head)
        h0 = torch.randn(dimension, dtype=torch.float32)
        base_ids = torch.tensor([0, 1], dtype=torch.long)
        target_ids = torch.tensor([2, 3], dtype=torch.long)
        evaluator = FrozenJacobianCovector(
            tail,
            h0,
            base_ids,
            target_ids,
            lm_head,
        )
        audit = evaluator.sanity_check(
            cosine_threshold=0.99,
            relative_error_threshold=1e-5,
            admission_policy="record_only",
        )
        self.assertTrue(audit["admitted"])
        self.assertTrue(audit["diagnostic_passed"])
        self.assertGreater(audit["cosine"], 0.99999)
        self.assertLess(audit["relative_error"], 1e-5)
        self.assertEqual(audit["comparison"], "direct_grad_PW_at_h0_vs_Jz0T_lm_headT_beta0_same_hook_replay")


class LadderStatisticsTest(unittest.TestCase):
    def test_pertarget_does_not_require_complete_four(self) -> None:
        record = successful_record()
        targets = [0.3, 0.5, 0.7, 0.9]
        confirmatory = build_offtarget_rows([record], targets, "llama-3-8b")
        wide = build_pertarget_rows([record], targets, "llama-3-8b")

        confirmatory_output = [
            row
            for row in confirmatory
            if row["comparison"] == "output_fisher_vs_ours"
        ]
        wide_output = [
            row for row in wide if row["comparison"] == "output_fisher_vs_ours"
        ]
        self.assertTrue(all(row["n"] == 0 for row in confirmatory_output))
        self.assertEqual(
            {row["target"]: row["n"] for row in wide_output},
            {0.3: 1, 0.5: 0, 0.7: 0, 0.9: 0},
        )
        row_03 = next(row for row in wide_output if row["target"] == 0.3)
        self.assertEqual(row_03["median_ratio"], 3.0)

    def test_record_only_diagnostic_failure_is_not_rejection(self) -> None:
        record = successful_record()
        rows = build_admission_audit_rows([record], "llama-3-8b")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["n_attempted"], 1)
        self.assertEqual(row["n_sanity_fail"], 1)
        self.assertEqual(row["n_covector_admitted"], 1)
        self.assertEqual(row["n_covector_rejected"], 0)
        self.assertEqual(row["n_final"], 1)

    def test_main_audit_detects_absent_frozen_gate(self) -> None:
        records = [
            {
                "concept": "verb_third",
                "layer": 8,
                "status": "success",
                "sanity": {"passed": True},
            },
            {
                "concept": "verb_third",
                "layer": 8,
                "status": "calibration_failed",
                "sanity": {"passed": True},
            },
        ]
        audit = analyze_main(records)
        self.assertFalse(audit["contains_frozen_covector_gate"])
        self.assertEqual(audit["n_any_sanity_excluded"], 0)

    def test_all_seven_delivery_files_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_ladder_outputs(
                [successful_record()],
                tmp,
                [0.3, 0.5, 0.7, 0.9],
                default_model="llama-3-8b",
            )
            self.assertEqual(
                set(outputs),
                {
                    "offtarget",
                    "pooled",
                    "pertarget",
                    "direction",
                    "direction_summary",
                    "reachability",
                    "admission_audit",
                },
            )
            for path in outputs.values():
                self.assertTrue(Path(path).is_file())
                self.assertGreater(Path(path).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
