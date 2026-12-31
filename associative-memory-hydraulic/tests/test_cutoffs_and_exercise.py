"""Items from the QA audit: three different singular-value cutoffs, the learning-rate restriction, and the correct reading of the error of a worked noisy-cue example."""
import numpy as np
import pytest

import verify
from memory import EXACT_SPAN_RTOL, PINV_DEFAULT_RCOND, error_correction_memory, matrix_rank_default_rtol, numerical_rank, pseudo_inverse_memory


def test_the_three_cutoffs_are_different_numbers():
    assert PINV_DEFAULT_RCOND == 1e-15 and EXACT_SPAN_RTOL == 1e-10
    assert matrix_rank_default_rtol((28, 9)) == pytest.approx(28 * np.finfo(float).eps) and matrix_rank_default_rtol((28, 9)) == pytest.approx(6.2e-15, rel=0.01)
    assert len({PINV_DEFAULT_RCOND, matrix_rank_default_rtol((28, 9)), EXACT_SPAN_RTOL}) == 3


def _matrix_with_singular_values(s):
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.normal(size=(12, len(s))))
    V, _ = np.linalg.qr(rng.normal(size=(len(s), len(s))))
    return (U * np.asarray(s)) @ V.T


def test_plain_pinv_really_uses_rcond_1e_15_and_matrix_rank_uses_its_own_larger_tolerance():
    """Checks the NumPy behaviour the report relies on. sigma_min = 3e-15: above pinv's 1e-15 (kept) but below matrix_rank's 6.2e-15 for a 28 x 9 shape; our 1e-10 tolerance drops it."""
    A = _matrix_with_singular_values([1.0, 0.5, 3e-15])
    assert np.linalg.norm(np.linalg.pinv(A), 2) > 1e14                      # the tiny direction is kept by the plain pinv default
    assert np.linalg.norm(pseudo_inverse_memory(A, A, rank=2), 2) < 3       # a truncated pseudo-inverse drops it
    assert numerical_rank(A) == 2                                           # our diagnostic tolerance 1e-10
    B = _matrix_with_singular_values([1.0, 0.5, 5e-16])                     # below 1e-15: plain pinv drops it as well
    assert np.linalg.norm(np.linalg.pinv(B), 2) < 3


def test_error_correction_refuses_a_rate_that_cannot_converge():
    A = np.eye(3)
    with pytest.raises(ValueError, match="below 2"):
        error_correction_memory(A, A, eta=2.0)
    error_correction_memory(A, A, eta=1.99, max_epochs=3)                    # still a contraction for unit keys
    with pytest.raises(ValueError, match="below 2"):
        error_correction_memory(2 * A, 2 * A, eta=0.5)                      # |a|^2 = 4, so eta |a|^2 = 2: not a contraction


def test_one_update_scales_the_pair_residual_by_one_minus_eta_times_squared_length():
    a = np.array([0.6, 0.8, 0.0])
    b = np.array([1.0, -1.0])
    for eta in (0.3, 1.0, 1.7):
        M = np.zeros((2, 3)) + eta * np.outer(b, a)
        assert np.linalg.norm(b - M @ a) == pytest.approx(abs(1 - eta) * np.linalg.norm(b))


def test_worked_example_total_error_is_existing_cross_talk_plus_the_effect_of_the_noise():
    e = verify.chapter2_exercise_3()
    A, B, M = np.array(e["A"]), np.array(e["B"]), np.array(e["M_corr"])
    a3n = np.array([1 / 2, 1 / 6, 2 / 3, -1 / 2])
    clean = M @ A[:, 2] - B[:, 2]
    noise_part = M @ (a3n - A[:, 2])
    assert np.allclose(M @ a3n - B[:, 2], clean + noise_part)
    assert e["clean_recall_error"] == pytest.approx(np.linalg.norm(clean)) and e["perturbation_only_output"] == pytest.approx(np.linalg.norm(noise_part))
    # the numbers of the audit: 0.2581 of the 0.2883 is cross-talk that exists with no noise at all; the noise itself is enlarged only about 1.27 times
    assert round(e["clean_recall_error"], 4) == 0.2581 and round(e["perturbation_only_output"], 5) == 0.03442 and round(e["output_error"], 4) == 0.2883
    assert e["perturbation_gain"] == pytest.approx(1.2728, abs=1e-3) and e["perturbation_gain"] <= e["max_gain_of_M"]
    assert e["total_to_input_ratio"] > 10 > e["perturbation_gain"]          # the slide's ratio of total error to input error is NOT the gain of the noise
