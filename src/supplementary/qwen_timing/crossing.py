"""Original crossing arithmetic, with scalar-only diagnostics and no extra forwards."""

from __future__ import annotations

from timing_data import TARGETS


def find_crossings(evaluate, tail, path, h0, p_orig, groups):
    hits, diagnostics = {}, {}
    for target in TARGETS:
        key = f"{target:g}"
        diagnostics[key] = dict(status="no_crossing", target_pw=target, actual_probability=None,
                                best_target_error=None, iterations=0)
        for left, right in zip(path, path[1:]):
            if not evaluate._crossed(float(left["concept_prob"]), float(right["concept_prob"]), target, 1e-3):
                continue
            row, detail = bisect_target(evaluate, tail, left["h"], right["h"], h0, p_orig, groups, target)
            row.update(segment_start_step=int(left["step"]), segment_end_step=int(right["step"]))
            hits[key], diagnostics[key] = row, detail
            break
    return hits, diagnostics


def bisect_target(evaluate, tail, h_left, h_right, h0, p_orig, groups, target):
    def eval_pw(h):
        row = evaluate.evaluate_h_state(tail, h, h0, p_orig, groups)
        return float(row["concept_prob"]), row

    p_left, row_left = eval_pw(h_left)
    p_right, row_right = eval_pw(h_right)
    initial_left, initial_right = p_left, p_right
    lo, hi, iterations, equal_count = 0., 1., 0, 0
    previous = None

    def finish(row, fraction):
        error = abs(float(row["concept_prob"]) - target)
        row.update(target_pw=target, target_error=error, segment_fraction=float(fraction))
        detail = dict(status="within_tolerance" if error <= 1e-3 else "best_effort_outside_tolerance",
                      target_pw=target, actual_probability=float(row["concept_prob"]), best_target_error=error,
                      iterations=iterations, initial_left_probability=initial_left, initial_right_probability=initial_right,
                      final_left_probability=p_left, final_right_probability=p_right, interval_fraction_width=hi-lo,
                      repeated_midpoint_probability_count=equal_count,
                      stagnation_suspected=equal_count > 0 and error > 1e-3)
        return row, detail

    if abs(p_left - target) <= 1e-3:
        return finish(row_left, 0.)
    if abs(p_right - target) <= 1e-3:
        return finish(row_right, 1.)
    increasing = p_right >= p_left
    # Deliberately retain the original best-row initialization and updates.
    best_row, best_err, best_s = row_right, abs(p_right-target), 1.
    for _ in range(30):
        mid = .5 * (lo + hi)
        h_mid = h_left + mid * (h_right - h_left)
        p_mid, row_mid = eval_pw(h_mid)
        iterations += 1
        equal_count += int(previous is not None and p_mid == previous)
        previous = p_mid
        error = abs(p_mid - target)
        if error < best_err:
            best_row, best_err, best_s = row_mid, error, mid
        if error <= 1e-3:
            best_row, best_err, best_s = row_mid, error, mid
            break
        move_left = (p_mid < target) if increasing else (p_mid > target)
        if move_left:
            lo, p_left = mid, p_mid
        else:
            hi, p_right = mid, p_mid
    return finish(best_row, best_s)
