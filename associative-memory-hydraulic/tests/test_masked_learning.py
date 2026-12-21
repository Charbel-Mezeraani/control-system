"""The learned mask-specific readout (src/masked_learning.py): its algebra, its leakage safety and its relation to the project's mask-aware ridge."""
import numpy as np
import pytest

from masked_learning import (EPOCH_GRID, check_rate, masked_associations, penalized_gradient_readout, pinv_readout, recall, ridge_readout, train_error_correction)
from memory import masked_ridge_recall, unit_columns


def _keys(p=12, q=4, seed=0, dependent=False):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(p, q))
    if dependent:
        A[:, -1] = A[:, 0] + 2.0 * A[:, 1]                                          # the last key is a combination of two others
    return unit_columns(A) if not dependent else A / np.linalg.norm(A, axis=0)


def test_ridge_readout_is_exactly_what_masked_ridge_recall_applies_to_the_observed_part():
    A = _keys(p=28, q=9, seed=1)
    hid = np.array([4, 5])
    obs = np.setdiff1d(np.arange(28), hid)
    X = np.random.default_rng(2).normal(size=(28, 7))
    lam = 0.1
    W = ridge_readout(A, obs, hid, lam)
    assert W.shape == (2, 26)
    assert np.allclose(masked_ridge_recall(A, X, obs, lam)[hid], recall(W, X, obs))


def test_penalized_training_converges_to_the_ridge_readout_so_the_two_routes_are_one_model():
    A = _keys(p=14, q=5, seed=3)
    hid, obs = np.array([2, 3]), np.setdiff1d(np.arange(14), [2, 3])
    U, V = masked_associations(A, obs, hid)
    lam = 0.05
    W = penalized_gradient_readout(U, V, lam)
    assert np.allclose(W, ridge_readout(A, obs, hid, lam), atol=1e-8)


def test_unpenalized_error_correction_converges_to_the_minimum_norm_interpolant_even_for_dependent_keys():
    for dependent in (False, True):
        A = _keys(p=16, q=5, seed=4, dependent=dependent)
        hid, obs = np.array([0, 1]), np.setdiff1d(np.arange(16), [0, 1])
        U, V = masked_associations(A, obs, hid)
        snaps, err = train_error_correction(U, V, eta=0.5, epochs=(0, 20000))
        target = pinv_readout(A, obs, hid)
        assert np.allclose(snaps[20000], target, atol=1e-6), dependent
        assert err[-1] < 1e-6 and err[0] > err[3] > err[30]           # the stored associations are learned (the dependence is consistent: V = W U has a solution)
        assert np.allclose(ridge_readout(A, obs, hid, 1e-12), target, atol=1e-5)  # ridge with a vanishing penalty is the same interpolant


def test_stopping_early_acts_like_a_ridge_penalty():
    """Every early-stopped readout is a spectral filter of the singular values of A_O, like ridge; for some lambda the two are close, and the untrained readout outputs 0."""
    A = _keys(p=28, q=9, seed=5)
    hid, obs = np.array([6, 7]), np.setdiff1d(np.arange(28), [6, 7])
    U, V = masked_associations(A, obs, hid)
    snaps, _ = train_error_correction(U, V, eta=0.5, epochs=(0, 3, 12, 2000))
    assert np.all(snaps[0] == 0)
    t = snaps[12]
    d = [np.linalg.norm(t - ridge_readout(A, obs, hid, lam)) for lam in np.logspace(-4, 1, 60)]
    assert min(d) < 0.25 * np.linalg.norm(t)
    assert np.linalg.norm(snaps[3]) < np.linalg.norm(snaps[12]) < np.linalg.norm(snaps[2000]) + 1e-12   # more epochs, a larger (less shrunk) readout


def test_the_readout_never_reads_the_hidden_positions_of_a_cue():
    A = _keys(p=28, q=9, seed=6)
    hid, obs = np.array([10, 11]), np.setdiff1d(np.arange(28), [10, 11])
    U, V = masked_associations(A, obs, hid)
    W = train_error_correction(U, V, 0.5, epochs=(0, 30))[0][30]
    X = np.random.default_rng(7).normal(size=(28, 5))
    X2 = X.copy()
    X2[hid] = np.random.default_rng(8).normal(size=(2, 5)) * 1e6                   # arbitrary garbage where the sensor is missing
    X3 = X.copy()
    X3[hid] = np.nan
    assert np.array_equal(recall(W, X, obs), recall(W, X2, obs)) and np.array_equal(recall(W, X, obs), recall(W, X3, obs))


def test_training_uses_only_the_stored_keys_and_is_deterministic():
    A = _keys(p=28, q=9, seed=9)
    hid, obs = np.array([0, 1]), np.setdiff1d(np.arange(28), [0, 1])
    U, V = masked_associations(A, obs, hid)
    a = train_error_correction(U, V, 0.1, epochs=EPOCH_GRID)[0]
    b = train_error_correction(U, V, 0.1, epochs=EPOCH_GRID)[0]
    assert set(a) == set(EPOCH_GRID) and all(np.array_equal(a[e], b[e]) for e in a) and all(np.all(np.isfinite(w)) for w in a.values())
    assert a[2000].shape == (2, 26)


def test_the_learning_rate_bound_and_a_zero_observed_part_are_handled_safely():
    U = np.array([[1.0, 0.0], [0.0, 0.0]])                                          # the second stored association has no observed part at all
    V = np.array([[0.3, 0.7]])
    with pytest.raises(ValueError):
        check_rate(U, 2.0)                                                           # eta ||u||^2 = 2: the residual would only change sign
    with pytest.raises(ValueError):
        check_rate(U, 0.0)
    W = train_error_correction(U, V, 0.5, epochs=(0, 50))[0][50]
    assert np.allclose(W, [[0.3, 0.0]])                                              # the empty pair is skipped, not rescaled: the first association is learned exactly


# ---------------------------------------------------------------------------------------------------------------- the saved exploratory results (src/masked_learning_experiment.py)
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
needs_results = pytest.mark.skipif(not (RES / "masked_learning_summary.csv").exists(), reason="run src/masked_learning_experiment.py first")


@needs_results
def test_the_experiment_reproduces_the_saved_benchmark_numbers_of_the_old_methods():
    import pandas as pd
    new = pd.read_csv(RES / "masked_learning_runs.csv")
    old = pd.read_csv(RES / "summary.csv")
    for split, exp in (("random", "main"), ("grouped", "grouped")):
        for m in ("zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"):
            a = new[(new.split == split) & (new.sigma == 0.0) & (new.method == m)].masked_rmse.mean()
            sel = old[(old.experiment == exp) & (old.k_hidden == 1) & (old.method == m)]
            sel = sel[sel.sigma == 0.0] if exp == "main" else sel
            assert a == pytest.approx(float(sel.masked_rmse_mean.iloc[0]), abs=(3e-4 if m == "pseudo_inverse" else 1e-5)), (split, m)   # plain pinv keeps a rounding-level direction (documented): its mean moves by up to ~1e-4 between runs/machines (grouped: 0.58215 saved, 0.58207 today); the other methods agree to 1e-5


@needs_results
def test_ridge_retuned_on_the_same_one_sensor_cues_is_the_project_ridge_and_selections_come_from_the_fixed_grids():
    import pandas as pd
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(RES / "masked_learning_runs.csv")
    w = runs.pivot_table(index=["seed", "split", "sigma"], columns="method", values="masked_rmse")
    assert np.allclose(w.masked_ridge, w.ridge_k1, atol=1e-12)                       # both lambdas are 0.1 in every setup, so the two ridge variants coincide
    sel = pd.read_csv(RES / "masked_learning_selection.csv")
    assert len(sel) == 10 and set(sel.eta) <= set(cfg["eta_grid"]) and set(sel.epochs) <= set(EPOCH_GRID)
    assert set(sel.lambda_project) == set(sel.lambda_k1) == {0.1}


@needs_results
def test_no_estimator_gives_a_non_finite_value_and_the_gate_score_is_the_same_for_every_estimator():
    import pandas as pd
    g = pd.read_csv(RES / "masked_learning_gate.csv")
    assert (g.nonfinite_rate == 0).all()
    a = g.pivot_table(index=["seed", "split"], columns="method", values="gate_accept_rate")
    assert np.allclose(a.lms_selected, a.masked_ridge) and np.allclose(a.nearest_prototype, a.masked_ridge)   # the gate sees only the observed cue and the stored patterns
