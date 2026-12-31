"""Data handling and experiment protocol: no leakage, fair corruption, reproducibility. Uses SYNTHETIC stand-in files only; no reported result depends on them."""
import json
from pathlib import Path

import numpy as np
import pytest

import data
import evaluate as ev
from memory import pseudo_inverse_memory

CFG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=1)
    out = raw / "features.npz"
    data.extract_features(raw, out)
    return data.load_features(out)


def test_features_are_mean_and_std_of_each_physical_sensor(feats):
    assert feats["X"].shape == (300, 28) and feats["names"][:2] == ["PS1_mean", "PS1_std"] and len(feats["sensors"]) == 14
    assert not any(n.startswith(v) for n in feats["names"] for v in data.VIRTUAL)


def test_misaligned_rows_are_refused(tmp_path):
    data.make_synthetic_raw(tmp_path, cycles=50, samples=10)
    s = (tmp_path / "PS2.txt").read_text().splitlines()
    (tmp_path / "PS2.txt").write_text("\n".join(s[:-1]) + "\n")
    with pytest.raises(ValueError, match="do not align"):
        data.extract_features(tmp_path, tmp_path / "f.npz")


def test_random_split_is_disjoint_complete_and_stratified(feats):
    pump = feats["profile"][:, 2]
    s = data.split_random(pump, seed=3)
    allx = np.concatenate(list(s.values()))
    assert len(allx) == len(set(allx)) == len(pump)
    for part in s.values():
        assert set(np.unique(pump[part])) == set(np.unique(pump))


def test_grouped_split_never_shares_an_operating_condition(feats):
    prof = feats["profile"]
    s = data.split_grouped(prof, seed=3)
    conds = {k: {tuple(prof[i, :4]) for i in v} for k, v in s.items()}
    assert not (conds["train"] & conds["test"]) and not (conds["train"] & conds["val"]) and not (conds["val"] & conds["test"])
    allx = np.concatenate(list(s.values()))
    assert len(allx) == len(set(allx)) == len(prof)
    for part in s.values():
        assert set(np.unique(prof[part, 2])) == set(np.unique(prof[:, 2]))


def test_the_scaler_is_fitted_on_training_cycles_only(feats):
    s = data.split_random(feats["profile"][:, 2], 0)
    sc = data.Standardizer().fit(feats["X"][s["train"]])
    assert np.allclose(sc.transform(feats["X"][s["train"]]).mean(axis=0), 0, atol=1e-9)
    assert not np.allclose(sc.transform(feats["X"][s["test"]]).mean(axis=0), 0, atol=1e-9)


def test_hiding_a_sensor_hides_both_its_mean_and_its_std(feats):
    idx = data.feature_indices(feats["names"], ["PS2"])
    assert [feats["names"][i] for i in idx] == ["PS2_mean", "PS2_std"]


def test_corruption_zeroes_hidden_features_keeps_the_clean_data_and_is_reproducible():
    Z = np.random.default_rng(0).normal(size=(20, 6))
    h = np.array([1, 4])
    a = data.corrupt(Z, h, 0.5, np.random.default_rng(9))
    b = data.corrupt(Z, h, 0.5, np.random.default_rng(9))
    assert np.array_equal(a, b) and np.all(a[h] == 0) and not np.array_equal(a[0], Z.T[0])
    assert np.allclose(data.corrupt(Z, np.array([], int), 0.0, np.random.default_rng(1)), Z.T)
    assert Z.shape == (20, 6)


def test_stored_signatures_come_from_training_cycles_only(feats):
    cfg = dict(CFG)
    S1 = ev.Setup(feats, cfg, 0)
    X2 = feats["X"].copy()
    X2[S1.idx["test"]] += 1000.0                                  # change every test cycle: the stored memory must not move
    S2 = ev.Setup({**feats, "X": X2}, cfg, 0)
    assert np.array_equal(S1.A, S2.A) and np.array_equal(S1.M_pinv, S2.M_pinv)
    X3 = feats["X"].copy()
    X3[S1.idx["val"]] += 1000.0
    assert np.array_equal(ev.Setup({**feats, "X": X3}, cfg, 0).A, S1.A)


def test_stored_keys_have_unit_length_and_pseudo_inverse_recalls_them_exactly(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    assert np.allclose(np.linalg.norm(S.A, axis=0), 1) and S.q == 9 and S.A.shape == (28, 9)
    if np.linalg.matrix_rank(S.A) == S.q:
        assert np.allclose(S.M_pinv @ S.A, S.A, atol=1e-8)


def test_zero_fill_error_is_exactly_the_rms_of_the_hidden_clean_values(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    r = ev.evaluate(S, "test", 1, 0.0)["zero_fill"]
    Z = S.Z["test"]
    sq = sum(np.sum(Z.T[data.feature_indices(S.names, p)] ** 2) for p in S.patterns(1))
    n = sum(len(data.feature_indices(S.names, p)) * Z.shape[0] for p in S.patterns(1))
    assert r["masked_rmse"] == pytest.approx(np.sqrt(sq / n))


def test_there_is_no_masked_error_when_nothing_is_hidden(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    r = ev.evaluate(S, "test", 0, 0.0)
    assert all(v["masked_rmse"] is None for v in r.values()) and r["zero_fill"]["full_rmse"] == 0.0


def test_every_method_sees_the_same_corrupted_cues(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    S.tune_lambda()
    a = ev.evaluate(S, "test", 1, 0.5)
    b = ev.evaluate(S, "test", 1, 0.5)
    assert a == b                                                 # same seeds -> identical numbers for every method


def test_the_mask_aware_lambda_is_chosen_on_validation_only(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    lam = S.tune_lambda()
    X2 = feats["X"].copy()
    X2[S.idx["test"]] *= 5.0
    S2 = ev.Setup({**feats, "X": X2}, dict(CFG), 0)
    assert S2.tune_lambda() == lam


def test_every_lambda_candidate_is_scored_on_identical_validation_cues_and_masks(feats, monkeypatch):
    """The ridge lambda candidates must be compared on the SAME noisy cues and the SAME hidden-sensor masks; otherwise the choice partly reflects which noise sample each lambda got."""
    S = ev.Setup(feats, dict(CFG), 0)
    seen: dict = {}
    real = ev.masked_ridge_recall

    def spy(A, X, observed, lam):
        seen.setdefault(lam, []).append((np.array(X, copy=True), np.array(observed, copy=True)))
        return real(A, X, observed, lam)

    monkeypatch.setattr(ev, "masked_ridge_recall", spy)
    S.tune_lambda()
    grid = list(CFG["ridge_lambda_grid"])
    assert set(seen) == set(grid) and len(grid) > 1
    ref = seen[grid[0]]
    assert len(ref) > 0
    Zv = S.Z["val"].T
    assert any(np.any(X[o] != Zv[o]) for X, o in ref), "the test needs noisy cues in the tuning set, or it cannot detect the original defect"
    for lam in grid[1:]:
        assert len(seen[lam]) == len(ref)
        for (X0, o0), (X1, o1) in zip(ref, seen[lam]):
            assert np.array_equal(o0, o1), "different hidden-sensor mask for this candidate"
            assert np.array_equal(X0, X1), "different noisy cue for this candidate"


def test_tuning_lambda_does_not_depend_on_the_order_of_the_candidates(feats):
    """With identical cues for every candidate, reversing the grid cannot change which lambda wins."""
    forward = ev.Setup(feats, dict(CFG), 0).tune_lambda()
    cfg_rev = dict(CFG, ridge_lambda_grid=list(reversed(CFG["ridge_lambda_grid"])))
    assert ev.Setup(feats, cfg_rev, 0).tune_lambda() == forward


def test_the_stored_signatures_are_dependent_by_construction(feats):
    """The scaler is fitted on the training cycles and every stored signature is a cluster mean, so sum_j size_j p_j = 0: the unit keys are exactly dependent and the 'rank q' that
    numpy reports is decided by rounding noise. The numerical rank is q - 1 and the smallest relative singular value sits at rounding level."""
    f = ev.Setup(feats, dict(CFG), 0).facts()
    assert f["dependence_residual"] < 1e-6
    assert f["numerical_rank"] == f["q"] - 1
    assert f["sigma_rel"][-1] < 1e-9


def test_cutoff_experiment_uses_the_same_cues_as_the_main_experiment(feats):
    """The full-rank pseudo-inverse row of the cutoff experiment must equal the main experiment's pseudo-inverse number: same memory, same cues (also with noise)."""
    S = ev.Setup(feats, dict(CFG), 0)
    for k, sigma in ((1, 0.0), (2, 0.0), (1, 0.5)):
        main = ev.evaluate(S, "test", k, sigma)["pseudo_inverse"]["masked_rmse"]
        assert ev.masked_rmse_for_memory(S, S.M_pinv, "test", k, sigma) == pytest.approx(main, rel=1e-12)
    rows = ev.cutoff_experiment(S, CFG["pinv_rank_grid"])
    chapter = [r for r in rows if r["variant"] == "chapter_pinv"][0]
    assert chapter["test_k1"] == pytest.approx(ev.evaluate(S, "test", 1, 0.0)["pseudo_inverse"]["masked_rmse"], rel=1e-12)
    assert sum(r["selected"] for r in rows) == 1 and not chapter["selected"]
    assert all(r["rank_kept"] == r["rank_requested"] for r in rows if r["variant"] != "chapter_pinv" and r["rank_requested"] <= S.q - 1)


def test_the_truncation_rank_is_chosen_on_validation_only(feats):
    S = ev.Setup(feats, dict(CFG), 0)
    r = S.tune_rank(CFG["pinv_rank_grid"])
    X2 = feats["X"].copy()
    X2[S.idx["test"]] *= 5.0
    assert ev.Setup({**feats, "X": X2}, dict(CFG), 0).tune_rank(CFG["pinv_rank_grid"]) == r


def test_the_experiment_is_deterministic_for_a_seed(feats):
    A = ev.Setup(feats, dict(CFG), 2)
    B = ev.Setup(feats, dict(CFG), 2)
    assert np.array_equal(A.A, B.A) and np.array_equal(A.idx["test"], B.idx["test"])
    assert not np.array_equal(ev.Setup(feats, dict(CFG), 3).idx["test"], A.idx["test"])


def test_controlled_similarity_raises_the_mean_key_similarity(feats):
    s0 = ev.Setup(feats, dict(CFG), 0, blend=0.0).facts()["mean_abs_similarity"]
    s9 = ev.Setup(feats, dict(CFG), 0, blend=0.95).facts()["mean_abs_similarity"]
    assert s9 > s0
