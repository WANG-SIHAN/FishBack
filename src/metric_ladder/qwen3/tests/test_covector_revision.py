from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from frozen_covector import FrozenJacobianCovector  # noqa: E402
from ladder_stats import build_admission_audit_rows, write_ladder_outputs  # noqa: E402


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
    return {"target_error": 0.0, "kl_offtarget": float(kl)}


def successful_record() -> dict:
    targets = ("0.3", "0.5", "0.7", "0.9")
    return {
        "experiment_version": "test",
        "case_key": "qwen3|verb_third|L6|C0",
        "model_key": "qwen3",
        "concept": "verb_third",
        "layer": 6,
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


class QwenCovectorRevisionTest(unittest.TestCase):
    def test_same_point_chain_rule_matches(self) -> None:
        torch.manual_seed(11)
        dimension = 6
        vocabulary = 9
        lm_head = torch.nn.Linear(dimension, vocabulary, bias=False, dtype=torch.float32)
        tail = ToyTail(torch.randn(dimension, dimension), lm_head)
        evaluator = FrozenJacobianCovector(
            tail,
            torch.randn(dimension),
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([2, 3], dtype=torch.long),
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

    def test_record_only_failure_is_audited_not_rejected(self) -> None:
        row = build_admission_audit_rows([successful_record()], "qwen3-8b")[0]
        self.assertEqual(row["n_sanity_fail"], 1)
        self.assertEqual(row["n_covector_admitted"], 1)
        self.assertEqual(row["n_covector_rejected"], 0)
        self.assertEqual(row["n_final"], 1)

    def test_seven_outputs_are_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outputs = write_ladder_outputs(
                [successful_record()],
                tmp,
                [0.3, 0.5, 0.7, 0.9],
                default_model="qwen3-8b",
            )
            self.assertEqual(len(outputs), 7)
            self.assertIn("pertarget", outputs)
            self.assertIn("admission_audit", outputs)
            self.assertTrue(all(Path(path).stat().st_size > 0 for path in outputs.values()))


if __name__ == "__main__":
    unittest.main()
