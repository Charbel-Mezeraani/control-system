"""The chapter's mathematics, checked against hand calculations and the professor's exam exercise."""
import numpy as np
import pytest

import verify
from memory import (correlation_memory, cross_talk, error_correction_memory, gram, gram_schmidt, masked_ridge_recall, mean_abs_similarity, pseudo_inverse_memory, unit_columns)


def test_a_zero_key_cannot_be_stored():
    with pytest.raises(ValueError):
        unit_columns(np.array([[1.0, 0.0], [0.0, 0.0]]))


def test_unit_columns_have_length_one():
    A = np.random.default_rng(0).normal(size=(6, 4))
    assert np.allclose(np.linalg.norm(unit_columns(A), axis=0), 1)


def test_matrix_shapes_follow_the_course():
    A, B = np.ones((5, 3)), np.ones((2, 3))                    # p = 5, q = 3, m = 2
    assert correlation_memory(A, B).shape == (2, 5) and pseudo_inverse_memory(A, B).shape == (2, 5)


def test_hand_example_cross_talk_is_0_6_and_pinv_is_exact():
    h = verify.hand_example()
    assert np.allclose(h["corr_recall_a1"], [1, 0.6]) and np.allclose(h["pinv_recall_a1"], [1, 0]) and all(h["checks"].values())


def test_exam_2021_exercise_4_matches_the_hand_calculation():
    e = verify.exam_exercise_2021()
    assert np.allclose(e["M1_correlation"], [[1, -1, 1, 0], [-1, 0, 0, 1], [1, 1, 0, -1]])          # worked out on paper: sum of b_k a_k^T
    assert e["M2_exact_fractions"] == [["2/3", "-1", "1/3", "-1/3"], ["-1", "0", "0", "1"], ["1", "1", "0", "-1"]]
    assert e["rank_A"] == 3 and all(e["checks"].values())
    # these keys are not unit length (|a2|^2 = 2) and a2, a3 are not orthogonal (a2 . a3 = 1), so the correlation memory distorts the scale AND adds cross-talk:
    # M1 a2 = |a2|^2 b2 + (a3 . a2) b3 = 2 b2 + b3
    A, B = np.array(e["A"], float), np.array(e["B"], float)
    assert np.allclose(correlation_memory(A, B) @ A[:, 1], 2 * B[:, 1] + B[:, 2])


def test_orthonormal_keys_make_correlation_and_pseudo_inverse_identical():
    Q = gram_schmidt(np.random.default_rng(3).normal(size=(8, 4)))
    B = np.random.default_rng(4).normal(size=(3, 4))
    assert np.allclose(correlation_memory(Q, B), pseudo_inverse_memory(Q, B))
    assert np.allclose(cross_talk(Q, B, 0), 0)


def test_independent_keys_give_exact_clean_recall_with_the_pseudo_inverse():
    rng = np.random.default_rng(5)
    A, B = rng.normal(size=(9, 4)), rng.normal(size=(3, 4))
    assert np.linalg.matrix_rank(A) == 4 and np.allclose(pseudo_inverse_memory(A, B) @ A, B)


def test_dependent_keys_cannot_all_be_recalled_exactly():
    a = np.array([1.0, 0.0, 0.0])
    A = np.stack([a, 2 * a, [0, 1, 0]], axis=1)                  # the second key is a multiple of the first
    B = np.array([[1.0, 0.0, 0.0]])
    assert not np.allclose(pseudo_inverse_memory(A, B) @ A, B)


def test_error_correction_update_on_one_pair():
    r = verify.update_rule_check()
    assert all(r["checks"].values())


def test_error_correction_from_zero_converges_to_the_projector_for_independent_unit_keys():
    c = verify.convergence_check()
    assert all(c["checks"].values()) and c["distance_to_pinv"] < 1e-8


def test_error_correction_rejects_a_non_positive_learning_rate():
    with pytest.raises(ValueError):
        error_correction_memory(np.eye(3), np.eye(3), eta=0.0)


def test_error_correction_history_decreases_for_a_valid_rate():
    A = unit_columns(np.random.default_rng(6).normal(size=(10, 4)))
    _, h = error_correction_memory(A, A, eta=0.5, max_epochs=50, tol=0)
    assert np.all(np.diff(h[:, 1]) <= 1e-12) and h[-1, 1] < h[0, 1]


def test_gram_schmidt_projector_equals_the_pseudo_inverse_projector():
    g = verify.gram_schmidt_check()
    assert g["orthonormal"] and g["same_span_projector_as_pinv"] and g["max_difference"] < 1e-12


def test_gram_matrix_has_unit_diagonal_for_unit_keys_and_similarity_is_between_0_and_1():
    A = unit_columns(np.random.default_rng(7).normal(size=(6, 5)))
    assert np.allclose(np.diag(gram(A)), 1) and 0 <= mean_abs_similarity(A) <= 1


def test_mask_aware_ridge_with_everything_observed_and_no_ridge_equals_the_pseudo_inverse_recall():
    rng = np.random.default_rng(8)
    A = unit_columns(rng.normal(size=(10, 4)))
    X = rng.normal(size=(10, 6))
    assert np.allclose(masked_ridge_recall(A, X, np.arange(10), 0.0), pseudo_inverse_memory(A, A) @ X)


def test_mask_aware_ridge_ignores_the_hidden_coordinates():
    rng = np.random.default_rng(9)
    A = unit_columns(rng.normal(size=(10, 4)))
    X = rng.normal(size=(10, 3))
    obs = np.array([0, 1, 2, 3, 4, 5])
    X2 = X.copy()
    X2[6:] = 123.0                                               # whatever sits in the hidden coordinates must not matter
    assert np.allclose(masked_ridge_recall(A, X, obs, 0.1), masked_ridge_recall(A, X2, obs, 0.1))


def test_all_verification_checks_pass():
    r = verify.run_all()
    assert r["all_checks_pass"] and r["n_checks"] == 14
