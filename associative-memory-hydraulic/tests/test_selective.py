"""Accept/flag gate and the key-choice comparison: the score uses no hidden value, the threshold uses validation cycles only, the cues are the main experiment's, the references are sound.
Synthetic stand-in data only; no reported result depends on it."""
import json
from pathlib import Path

import numpy as np
import pytest

import data
import evaluate as ev
import selective as sel

CFG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_sel")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=1)
    out = raw / "features.npz"
    data.extract_features(raw, out)
    return data.load_features(out)


@pytest.fixture(scope="module")
def S(feats):
    s = ev.Setup(feats, dict(CFG), 0)
    s.tune_lambda()
    return s


def test_score_is_the_rms_distance_to_the_nearest_pattern_over_observed_coordinates_only():
    rng = np.random.default_rng(0)
    P, X = rng.normal(size=(6, 3)), rng.normal(size=(6, 5))
    obs = np.array([0, 1, 3, 5])
    want = [min(np.sqrt(np.mean((X[obs, i] - P[obs, j]) ** 2)) for j in range(3)) for i in range(5)]
    assert np.allclose(sel.nearest_score(P, X, obs), want)
    X2 = X.copy()
    X2[[2, 4]] = 99.0                                                       # whatever sits in the hidden coordinates cannot change the score
    assert np.array_equal(sel.nearest_score(P, X2, obs), sel.nearest_score(P, X, obs))


def test_the_score_of_a_stored_pattern_is_zero_and_grows_with_distance():
    P = np.random.default_rng(1).normal(size=(8, 4))
    obs = np.arange(8)
    assert np.allclose(sel.nearest_score(P, P, obs), 0)
    far = P[:, [0]] + 3.0
    assert sel.nearest_score(P, far, obs)[0] > 0


def test_case_table_has_the_same_cues_and_errors_as_the_main_experiment(S):
    for k, sigma in ((1, 0.0), (2, 0.0), (1, 0.5)):
        tab = sel.case_table(S, "test", k, sigma)
        ref = ev.evaluate(S, "test", k, sigma)
        for m in ref:
            assert sel._rmse(tab["sq"][m], tab["n_hidden"]) == pytest.approx(ref[m]["masked_rmse"], rel=1e-12)
            assert sel._mae(tab["ab"][m], tab["n_hidden"]) == pytest.approx(ref[m]["masked_mae"], rel=1e-12)
        assert len(tab["score"]) == S.Z["test"].shape[0] * len(S.patterns(k))


def test_threshold_uses_validation_cycles_only(feats):
    tau = sel.calibrate_threshold(ev.Setup(feats, dict(CFG), 0), 0.8)
    X2 = feats["X"].copy()
    S0 = ev.Setup(feats, dict(CFG), 0)
    X2[S0.idx["test"]] *= 7.0                                               # change every test cycle: the threshold must not move
    assert sel.calibrate_threshold(ev.Setup({**feats, "X": X2}, dict(CFG), 0), 0.8) == tau
    X3 = feats["X"].copy()
    X3[S0.idx["val"]] += 5.0                                                # change the validation cycles: it must move
    assert sel.calibrate_threshold(ev.Setup({**feats, "X": X3}, dict(CFG), 0), 0.8) != tau


def test_threshold_accepts_the_target_share_of_validation_cases(S):
    tau = sel.calibrate_threshold(S, 0.8)
    tab = sel.case_table(S, "val", 1, 0.0)
    assert abs(float(np.mean(tab["score"] <= tau)) - 0.8) < 0.005


def test_accepted_and_flagged_cases_recombine_to_the_whole_and_the_oracle_is_a_lower_bound(S):
    tab = sel.case_table(S, "test", 1, 0.0)
    tau = sel.calibrate_threshold(S, 0.8)
    m = sel.gate_metrics(tab, tau, 1.0, 30, np.random.default_rng(0))
    for meth, r in m.items():
        n_acc = round(r["accepted_frac"] * r["n_cases"])
        n_flag = r["n_cases"] - n_acc
        assert n_flag > 0
        pooled = np.sqrt((r["rmse_acc"] ** 2 * n_acc + r["rmse_flag"] ** 2 * n_flag) / r["n_cases"])
        assert pooled == pytest.approx(r["rmse_all"], rel=1e-9)
        assert r["rmse_oracle_acc"] <= r["rmse_acc"] + 1e-12 and r["rmse_oracle_acc"] <= r["rmse_random_acc"] + 1e-12
        assert 0 <= r["bad_flagged_share"] <= 1 or np.isnan(r["bad_flagged_share"])


def _toy_table(score, sq, nh=2):
    return {"score": np.asarray(score, float), "sq": {"m": np.asarray(sq, float)}, "ab": {"m": np.sqrt(np.asarray(sq, float))}, "n_hidden": nh}


def test_an_informative_score_is_rewarded_and_an_uninformative_one_is_not():
    rng = np.random.default_rng(3)
    sq = rng.exponential(1.0, 4000)
    good = _toy_table(sq + rng.normal(0, 0.05, 4000), sq)                   # the score tracks the error
    noise = _toy_table(rng.normal(size=4000), sq)                           # the score is independent of the error
    tau_g, tau_n = np.quantile(good["score"], 0.8), np.quantile(noise["score"], 0.8)
    g = sel.gate_metrics(good, tau_g, 1.0, 50, np.random.default_rng(0))["m"]
    n = sel.gate_metrics(noise, tau_n, 1.0, 50, np.random.default_rng(0))["m"]
    assert g["rmse_acc"] < 0.6 * g["rmse_flag"] and g["auroc"] > 0.95 and g["spearman"] > 0.95
    assert abs(n["auroc"] - 0.5) < 0.06 and abs(n["spearman"]) < 0.06 and n["rmse_acc"] == pytest.approx(n["rmse_random_acc"], rel=0.08)


def test_risk_coverage_ends_at_the_overall_error_and_never_beats_the_oracle(S):
    tab = sel.case_table(S, "test", 1, 0.0)
    rows = sel.risk_coverage(tab, [0.5, 1.0])
    for r in rows:
        assert r["rmse_oracle_order"] <= r["rmse_score_order"] + 1e-12
        if r["coverage"] == 1.0:
            assert r["rmse_score_order"] == pytest.approx(sel._rmse(tab["sq"][r["method"]], tab["n_hidden"]), rel=1e-12)


def test_per_sensor_rows_cover_every_sensor_and_their_cases_add_up(S):
    tab = sel.case_table(S, "test", 1, 0.0)
    rows = [r for r in sel.per_sensor(tab, sel.calibrate_threshold(S, 0.8)) if r["method"] == "pseudo_inverse"]
    assert sorted(r["sensor"] for r in rows) == sorted(S.sensors)
    assert np.mean([r["accepted_frac"] for r in rows]) == pytest.approx(np.mean(tab["score"] <= sel.calibrate_threshold(S, 0.8)), abs=1e-9)


# ---------------------------------------------------------------------------------------------------------- real-cycle keys
def test_real_cycle_keys_are_distinct_training_cycles_of_the_same_pump_state(feats):
    R = ev.Setup(feats, dict(CFG), 0, keys="real_cycle")
    C = ev.Setup(feats, dict(CFG), 0)
    assert len(set(R.key_rows.tolist())) == R.q == 9
    assert np.array_equal(R.P, R.Z["train"][R.key_rows].T)                  # every stored pattern IS a training cycle
    assert np.array_equal(R.pump["train"][R.key_rows], R.state)             # same pump state as the centroid it replaces
    assert np.allclose(np.linalg.norm(R.A, axis=0), 1) and R.A.shape == C.A.shape
    assert np.array_equal(R.idx["test"], C.idx["test"]) and np.array_equal(R.Z["test"], C.Z["test"])   # everything else is held fixed


def test_each_real_key_is_the_nearest_unused_training_cycle_to_its_centroid(feats):
    C = ev.Setup(feats, dict(CFG), 0)
    R = ev.Setup(feats, dict(CFG), 0, keys="real_cycle")
    taken = set()
    for j in range(C.q):
        cand = [i for i in np.flatnonzero(R.pump["train"] == C.state[j]) if i not in taken]
        best = min(cand, key=lambda i: (np.sum((R.Z["train"][i] - C.P[:, j]) ** 2), i))
        assert R.key_rows[j] == best
        taken.add(best)


def test_real_cycle_keys_do_not_depend_on_validation_or_test_cycles(feats):
    S0 = ev.Setup(feats, dict(CFG), 0, keys="real_cycle")
    X2 = feats["X"].copy()
    X2[S0.idx["test"]] += 1000.0
    X2[S0.idx["val"]] -= 1000.0
    assert np.array_equal(ev.Setup({**feats, "X": X2}, dict(CFG), 0, keys="real_cycle").A, S0.A)


def test_default_keys_are_still_the_centroids_and_unknown_rules_are_refused(feats):
    assert np.array_equal(ev.Setup(feats, dict(CFG), 0).A, ev.Setup(feats, dict(CFG), 0, keys="centroid").A)
    with pytest.raises(ValueError):
        ev.Setup(feats, dict(CFG), 0, keys="random")
