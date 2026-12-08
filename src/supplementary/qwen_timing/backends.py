"""Qwen-only adapter; geometry and trajectory remain the final main methods."""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from calibration import calibrate_fixed, calibrate_iterative, failure, resource_failure
from crossing import find_crossings


def load_sources():
    directory = Path(__file__).resolve().parents[2] / "qwen3"
    names = ("forward", "gradient", "fisher", "evaluate", "calibrate", "baselines", "data", "gsvd", "steering")
    for name in names:
        prior = sys.modules.get(name)
        if prior is not None and hasattr(prior, "__file__") and Path(prior.__file__).parent != directory:
            raise RuntimeError("Run this package in its own Python process; conflicting flat main-source imports.")
    sys.path.insert(0, str(directory))
    return SimpleNamespace(**{name: importlib.import_module(name) for name in names})


def centered_H(W_U, logits):
    p = logits.float().softmax(0)
    values, indices = p.topk(min(1000, p.numel()))
    weights = values / values.sum().clamp_min(1e-30)
    W = W_U[indices].float().to(logits.device)
    scaled = torch.sqrt(weights).unsqueeze(1) * W
    mean = (weights.unsqueeze(1) * W).sum(0)
    H = scaled.T @ scaled - torch.outer(mean, mean)
    return .5 * (H + H.T)


class Backend:
    key, layer = "qwen3-8b", 18

    def __init__(self, model, modules, groups, caa, device, sign_policy="training_defined", synchronize=None):
        self.model, self.m, self.groups, self.caa, self.device = model, modules, groups, caa, device
        self.sign_policy = sign_policy
        self.base_ids, self.target_ids = modules.gradient.build_concept_id_tensors(groups, device)
        self.W = model.lm_head.weight.detach()
        self.actual_jvp_methods = set()
        self.sync = synchronize or (lambda: torch.cuda.synchronize(device))

    def setup(self, case, method):
        tail = self.m.forward.LLMTail(self.model, case["gpu_input_ids"], self.layer, int(case["position"]))
        state = dict(tail=tail, h0=tail.h0.detach().float(), p0=tail.logits_full.float().softmax(0).detach())
        if method == "FishBack":
            H = centered_H(self.W, tail.logits_full)
            q, _ = self.m.gradient.compute_concept_gradient(tail, state["h0"], self.base_ids, self.target_ids)
            values, vectors, meta = self.m.gsvd.randomized_G_svd_augmented(
                tail, state["h0"], H, q, rank=50, oversampling=20, n_hz_pullbacks=20,
                seed=42, show_progress=False, jvp_method="auto")
            state.update(values=values, vectors=vectors)
            self.actual_jvp_methods.update(meta["actual_jvp_methods"])
        return state

    def _fisher_calibration(self, state):
        m, tail, h0 = self.m, state["tail"], state["h0"]
        try:
            q0, pw0 = m.gradient.compute_concept_gradient(tail, h0, self.base_ids, self.target_ids)
            if not bool(torch.isfinite(q0).all()) or q0.norm() <= 0:
                return failure("invalid_initial_gradient")

            def direction(h):
                q, pw = m.gradient.compute_concept_gradient(tail, h, self.base_ids, self.target_ids)
                d, meta = m.steering.fisher_decomposed_direction_lowrank(
                    state["values"], state["vectors"], q, alpha_c=1., c_min=.5)
                if meta.get("is_degenerate"):
                    state["direction_fallback"] = True
                return d, {"pw": pw, **meta}

            cal = calibrate_iterative(m, tail, h0, self.groups, direction, "ours")
            cal.update(initial_pw_from_grad_forward=float(pw0), q_grad_norm=float(q0.norm().detach().cpu().item()))
            return cal
        except Exception as exc:
            return failure("initial_fisher_direction_failed", repr(exc))

    def _euclidean_calibration(self, state):
        m, tail = self.m, state["tail"]

        def direction(h):
            q, pw = m.gradient.compute_concept_gradient(tail, h, self.base_ids, self.target_ids)
            d, sign = m.calibrate.sign_correct_direction(tail, h, m.gradient.normalize(q), self.groups, eps=1e-3)
            return d, {"pw": pw, "q_grad_norm": float(q.norm().detach().cpu().item()), **sign}

        return calibrate_iterative(m, tail, state["h0"], self.groups, direction, "euclidean")

    def calibrate(self, state, method, *, schedule="lazy"):
        state.update(fallback_used=False, euclidean_fallback_called=False, euclidean_step_used=False,
                     fisher_calibration_s=0., euclidean_fallback_s=0., calibrations={})
        if method == "CAA":
            cal, direction = calibrate_fixed(self.m, state["tail"], state["h0"], self.groups, self.caa,
                                             self.base_ids, self.target_ids, sign_policy=self.sign_policy)
            state.update(calibration=cal, direction=direction)
            state["calibrations"]["caa"] = cal
            if cal.get("success"):
                state["step_size"] = float(cal["selected_step_size"])
            return bool(cal.get("success"))

        def timed_call(name, function, field):
            self.sync()
            start = time.perf_counter()
            try:
                cal = function(state)
                state["calibrations"][name] = cal
                return cal
            finally:
                self.sync()
                state[field] = time.perf_counter() - start

        def run_euclidean():
            state["euclidean_fallback_called"] = True
            return timed_call("euclidean", self._euclidean_calibration, "euclidean_fallback_s")

        if schedule not in {"eager", "lazy"}:
            raise ValueError("Unknown calibration schedule")
        euc = run_euclidean() if schedule == "eager" else None
        fisher = timed_call("fisher", self._fisher_calibration, "fisher_calibration_s")
        state["calibration"] = fisher
        if fisher.get("success"):
            state["step_size"] = float(fisher["selected_step_size"])
            return True
        if fisher.get("failure_reason") == "resource_or_model_error" or resource_failure(fisher.get("error", "")):
            return False
        euc = run_euclidean() if euc is None else euc
        if euc.get("success"):
            state.update(step_size=float(euc["selected_step_size"]), euclidean_step_used=True, fallback_used=True)
            return True
        return False

    def trajectory(self, state, method):
        if method == "CAA":
            return self.m.steering.run_fixed_direction_path(
                state["tail"], state["h0"], state["p0"], self.groups, state["direction"],
                state["step_size"], 30, .95, "caa", apply_sign_correction=False, sign_eps=1e-3)
        return self.m.steering.run_fisher_decomposed_path(
            state["tail"], state["h0"], self.base_ids, self.target_ids, state["p0"], self.groups,
            state["values"], state["vectors"], state["step_size"], 30, .95, 1., .5)

    def crossings(self, state, path):
        hits, diagnostics = find_crossings(self.m.evaluate, state["tail"], path, state["h0"], state["p0"], self.groups)
        state["crossing_diagnostics"] = diagnostics
        return hits

    def warmup(self, case):
        state = self.setup(case, "FishBack")
        tail, h = state["tail"], state["h0"]
        sanity = tail.sanity_check(threshold=1e-2)
        if not sanity["passed"]:
            raise RuntimeError(f"Hook sanity failed: {sanity}")
        _, z = tail.forward(h, grad=False)
        reconstruction = self.m.gsvd.verify_z_logits_consistency(
            z, self.W, tail.logits_full, softcap=None, bias=getattr(self.model.lm_head, "bias", None))
        H, _ = self.m.gsvd.compute_H_z(z, self.W, tail.logits_full, top_k=1000)
        preflight = self.m.gsvd.check_jvp_preflight(tail, h, H, seed=42, jvp_method="auto")
        if not reconstruction["passed"] or not preflight["passed"]:
            raise RuntimeError(f"Final-z/JVP preflight failed: {reconstruction}; {preflight}")
        q, _ = self.m.gradient.compute_concept_gradient(tail, h, self.base_ids, self.target_ids)
        d, _ = self.m.steering.fisher_decomposed_direction_lowrank(state["values"], state["vectors"], q, alpha_c=1., c_min=.5)
        self.m.evaluate.evaluate_h_state(tail, h+.1*d, h, state["p0"], self.groups)
        # CAA gets a single discarded operation, not a calibration search.
        caa_state = self.setup(case, "CAA")
        if self.sign_policy == "training_defined":
            d = self.m.gradient.normalize(self.caa.float()).to(caa_state["h0"].device)
        else:
            d, _ = self.m.calibrate.sign_correct_direction(caa_state["tail"], caa_state["h0"], self.caa, self.groups, eps=.01)
        self.m.evaluate.evaluate_h_state(caa_state["tail"], caa_state["h0"]+.1*d, caa_state["h0"], caa_state["p0"], self.groups)
        return dict(hook=sanity, reconstruction=reconstruction, jvp=preflight)
