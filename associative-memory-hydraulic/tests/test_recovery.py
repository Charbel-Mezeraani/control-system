"""Runtime recovery API (src/recovery.py): equivalence with the benchmark's mask-aware ridge, observed readings copied through, no access to hidden truth, leakage-safe fitting,
bad inputs, physical units, the gate, and one real held-out TS3 / PS4 example. Synthetic stand-in data for the mathematics; the real example uses the saved bundle."""
import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

import data
import evaluate as ev
import recovery as rec
import selective as sel
from memory import masked_ridge_recall

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_rec")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=2)
    out = raw / "features.npz"
    data.extract_features(raw, out)
    return data.load_features(out)


@pytest.fixture(scope="module")
def S(feats):
    s = ev.Setup(feats, dict(CFG), 0)
    s.tune_lambda()
    return s


@pytest.fixture(scope="module")
def model(S):
    return rec.RecoveryModel.from_setup(S)


@pytest.fixture(scope="module")
def Xtest(feats, S):
    return feats["X"][S.idx["test"]]                                         # physical units


def _cue(x, model, sensors):
    return rec.cycle_cue(x, model.missing_features(sensors)[1])


# ------------------------------------------------------------------------------------------------ equals the benchmark estimator
@pytest.mark.parametrize("sensors", [["TS3"], ["PS4"], ["FS1", "EPS1"], ["VS1", "PS2"]])
def test_runtime_estimate_on_missing_coordinates_equals_masked_ridge_recall(S, model, Xtest, sensors):
    _, h = model.missing_features(sensors)
    obs = np.setdiff1d(np.arange(S.p), h)
    for i in range(0, len(Xtest), 7):
        r = rec.recover(model, _cue(Xtest[i], model, sensors), sensors)
        cue = np.zeros((S.p, 1))
        cue[obs, 0] = S.Z["test"][i, obs]                                      # exactly the benchmark's cue: hidden coordinates 0
        ref = masked_ridge_recall(S.A, cue, obs, S.lam)[h, 0]
        assert np.allclose(model.to_standardized(r.repaired)[h], ref, atol=1e-10, rtol=0)


def test_gate_scoring_and_threshold_are_those_of_selective(S, model, Xtest):
    assert model.tau == pytest.approx(sel.calibrate_threshold(S, CFG["gate"]["target_accept_fraction"]), rel=0, abs=0)
    assert model.lam == S.lam and np.array_equal(model.P, S.P) and np.array_equal(model.A, S.A)
    h = model.missing_features("TS3")[1]
    obs = np.setdiff1d(np.arange(S.p), h)
    for i in range(0, len(Xtest), 11):
        r = rec.recover(model, _cue(Xtest[i], model, "TS3"), "TS3")
        want = float(sel.nearest_score(S.P, S.Z["test"][i:i + 1].T, obs)[0])    # scored on observed standardized coordinates only
        assert r.score == pytest.approx(want, abs=1e-10)
        assert (r.status == "ACCEPT") == (want <= model.tau)
        assert r.accepted_replacement == (r.status == "ACCEPT")


def test_the_gate_status_says_it_applies_to_the_ridge_estimate(model, Xtest):
    for i in range(0, 60, 5):
        r = rec.recover(model, _cue(Xtest[i], model, "PS4"), "PS4")
        assert "ridge" in r.gate_scope and "ridge" in r.status_text
        if r.status == "FLAG":
            assert "NOT as an accepted replacement" in r.status_text and r.estimates and not r.accepted_replacement


# ------------------------------------------------------------------------------------------------ observed readings are copied through
def test_observed_readings_are_unchanged_even_when_noisy(model, Xtest):
    rng = np.random.default_rng(3)
    _, h = model.missing_features(["PS4", "TS2"])
    obs = np.setdiff1d(np.arange(model.p), h)
    for i in range(0, len(Xtest), 13):
        for sigma in (0.0, 0.5):
            x = Xtest[i] + rng.normal(0, sigma, size=model.p) * model.std      # sigma in standardized units
            r = rec.recover(model, rec.cycle_cue(x, h), ["PS4", "TS2"])
            assert np.array_equal(r.repaired[obs], x[obs])                      # bit-for-bit, not "close"
            assert not np.array_equal(r.repaired[h], x[h])                      # the missing coordinates really are estimates


def test_the_callers_array_is_not_modified(model, Xtest):
    x = _cue(Xtest[0], model, "TS3")
    before = x.copy()
    rec.recover(model, x, "TS3")
    assert np.array_equal(x, before, equal_nan=True)


# ------------------------------------------------------------------------------------------------ the hidden truth never reaches the function
def test_recover_has_no_parameter_for_the_truth():
    params = inspect.signature(rec.recover).parameters
    assert list(params) == ["model", "x", "missing", "policy"]                   # the only extra parameter is the NAME of a decision policy, never data
    assert params["policy"].default == rec.DEFAULT_POLICY and isinstance(rec.DEFAULT_POLICY, str)


@pytest.mark.parametrize("filler", [np.nan, 0.0, 1e9, -3.5])
def test_changing_the_hidden_values_without_changing_the_cue_cannot_change_the_output(model, Xtest, filler):
    sensors = ["TS3", "FS2"]
    _, h = model.missing_features(sensors)
    base = rec.recover(model, rec.cycle_cue(Xtest[5], h), sensors)
    x = Xtest[5].copy()
    x[h] = filler                                                               # a different "truth" under the same cue and mask
    other = rec.recover(model, x, sensors)
    assert other.status == base.status and other.score == base.score and other.reasons == base.reasons
    assert np.array_equal(other.repaired[h], base.repaired[h]) and np.array_equal(other.repaired, base.repaired)


# ------------------------------------------------------------------------------------------------ fitting discipline
def test_scaler_keys_lambda_and_threshold_come_from_training_and_validation_only(feats, S, model):
    tr = S.idx["train"]
    assert np.allclose(model.mean, feats["X"][tr].mean(axis=0)) and np.allclose(model.std, feats["X"][tr].std(axis=0))
    assert model.lam in CFG["ridge_lambda_grid"]
    other = copy.deepcopy(feats)
    other["X"][S.idx["test"]] = np.random.default_rng(0).normal(size=other["X"][S.idx["test"]].shape) * 1000   # destroy every TEST cycle
    S2 = ev.Setup(other, dict(CFG), 0)
    m2 = rec.RecoveryModel.from_setup(S2)
    assert m2.model_id == model.model_id and m2.tau == model.tau and m2.lam == model.lam      # test cycles influence nothing in the model
    assert model.meta["counts"]["train"] + model.meta["counts"]["val"] + model.meta["counts"]["test"] == len(feats["X"])


def test_the_comparison_uses_the_same_cue_as_the_benchmark_methods(S, model, Xtest):
    sensors = ["TS3", "PS1"]
    _, h = model.missing_features(sensors)
    for i in (0, 9, 40):
        comp = rec.chapter2_comparison(model, _cue(Xtest[i], model, sensors), sensors)
        ref = S.reconstruct(S.Z["test"][i:i + 1], h, 0.0, np.random.default_rng(0))
        assert set(comp) == set(ref)
        for m in ref:
            assert np.allclose(comp[m], ref[m][h, 0], atol=1e-10), m


def test_save_and_load_round_trip(model, Xtest, tmp_path):
    model.save(tmp_path / "m.npz")
    m2 = rec.RecoveryModel.load(tmp_path / "m.npz")
    a, b = rec.recover(model, _cue(Xtest[3], model, "TS1"), "TS1"), rec.recover(m2, _cue(Xtest[3], m2, "TS1"), "TS1")
    assert m2.model_id == model.model_id and a.status == b.status and a.score == b.score and np.array_equal(a.repaired, b.repaired)


# ------------------------------------------------------------------------------------------------ bad input
def test_malformed_calls_raise_a_documented_error(model, Xtest):
    x = _cue(Xtest[0], model, "TS3")
    for bad_x in (x[:-1], np.zeros((model.p, 1)), np.zeros(0), "abc", None):
        with pytest.raises(rec.RecoveryInputError):
            rec.recover(model, bad_x, "TS3")
    for bad_mask in ("XX9", ["CE"], ["TS3", "TS3"], [], [3], 7):
        with pytest.raises(rec.RecoveryInputError):
            rec.recover(model, x, bad_mask)
    assert issubclass(rec.RecoveryInputError, ValueError)


def test_all_missing_and_non_finite_observed_values_flag_never_accept(model, Xtest):
    r = rec.recover(model, np.full(model.p, np.nan), model.sensors)
    assert r.status == "FLAG" and r.score is None and not r.estimates and r.repaired is None and "no observed sensor" in r.reasons[0]
    x = _cue(Xtest[0], model, "TS3")
    for v in (np.nan, np.inf, -np.inf):
        y = x.copy()
        y[0] = v
        r = rec.recover(model, y, "TS3")
        assert r.status == "FLAG" and r.score is None and r.repaired is None and "non-finite observed" in r.reasons[0] and not r.accepted_replacement


def test_more_missing_sensors_than_validated_are_flagged(model, Xtest):
    three = ["TS1", "TS2", "TS3"]
    r = rec.recover(model, _cue(Xtest[0], model, three), three)
    assert r.status == "FLAG" and any("validated" in s for s in r.reasons) and r.estimates


def test_non_finite_estimate_flags_without_a_nan_score(model, Xtest):
    broken = copy.deepcopy(model)
    broken.lam = float("nan")
    r = rec.recover(broken, _cue(Xtest[0], broken, "TS3"), "TS3")
    assert r.status == "FLAG" and not r.accepted_replacement and "not finite" in " ".join(r.reasons)
    assert r.score is None or np.isfinite(r.score)


# ------------------------------------------------------------------------------------------------ physical units
def test_estimates_are_in_physical_units_and_negative_std_is_flagged_not_clamped(model, S, Xtest):
    r = rec.recover(model, _cue(Xtest[2], model, "TS3"), "TS3")
    e = r.estimates[0]
    im, isd = model.names.index("TS3_mean"), model.names.index("TS3_std")
    assert (e.sensor, e.unit) == ("TS3", "°C") and rec.UNITS["PS4"] == "bar" and rec.UNITS["FS1"] == "l/min" and rec.UNITS["EPS1"] == "W" and rec.UNITS["VS1"] == "mm/s"
    z = model.to_standardized(r.repaired)
    assert e.mean == pytest.approx(float(S.scaler.inverse(z[None, :])[0, im]), rel=1e-12) and e.std == pytest.approx(float(S.scaler.inverse(z[None, :])[0, isd]), rel=1e-12)
    neg = copy.deepcopy(model)
    neg.mean[isd] = -1e6                                                        # forces an impossible standard deviation
    r = rec.recover(neg, _cue(Xtest[2], neg, "TS3"), "TS3")
    assert r.estimates[0].std < 0 and r.repaired[isd] == r.estimates[0].std     # reported as it is, never clamped
    assert r.status == "FLAG" and not r.accepted_replacement and any("negative" in s for s in r.reasons)


# ------------------------------------------------------------------------------------------------ a real held-out TS3 and PS4 example, offline
BUNDLE = ROOT / "results" / "live_demo_bundle.npz"


@pytest.mark.skipif(not BUNDLE.exists(), reason="prepared demo bundle not present")
def test_real_heldout_ts3_is_accepted_and_ps4_is_flagged_with_the_saved_scores():
    z = np.load(BUNDLE, allow_pickle=False)
    m = rec.RecoveryModel.from_arrays(z)
    X = z["heldout_X"]
    saved = json.loads((ROOT / "results" / "demo_case.json").read_text(encoding="utf-8"))["cases"]
    for label, cyc, sensor, want in (("typical_accepted", 405, "TS3", "ACCEPT"), ("ps4_failure", 0, "PS4", "FLAG")):
        assert saved[label]["cycle_in_test"] == cyc and saved[label]["sensor"] == sensor
        r = rec.recover(m, rec.cycle_cue(X[cyc], m.missing_features(sensor)[1]), sensor)
        K = saved[label]["keys"]["centroid"]
        assert r.status == want and r.score == pytest.approx(K["score"], abs=1e-9) and r.threshold == pytest.approx(K["threshold"], abs=1e-9)
        h = m.missing_features(sensor)[1]
        zt = (X[cyc][h] - m.mean[h]) / m.std[h]
        assert float(np.sqrt(np.mean((m.to_standardized(r.repaired)[h] - zt) ** 2))) == pytest.approx(K["rmse_hidden"]["masked_ridge"], abs=1e-9)
    assert m.model_id and m.meta["split"] == "random" and m.meta["seed"] == 0


@pytest.mark.skipif(not (BUNDLE.exists() and (ROOT / "data" / "processed" / "features.npz").exists()), reason="needs the bundle and the processed features")
def test_the_bundle_is_what_the_current_code_builds_from_the_features():
    feats = data.load_features(ROOT / "data" / "processed" / "features.npz")
    s = ev.Setup(feats, dict(CFG), 0, "random")
    m = rec.RecoveryModel.from_setup(s)
    z = np.load(BUNDLE, allow_pickle=False)
    assert rec.RecoveryModel.from_arrays(z).model_id == m.model_id
    assert np.array_equal(z["heldout_X"], feats["X"][s.idx["test"]])


# ------------------------------------------------------------------------------------------------ finite after conversion to physical units
@pytest.mark.parametrize("bad_mean", [np.inf, -np.inf, np.nan])
def test_an_estimate_that_is_infinite_in_physical_units_is_flagged_never_accepted(model, Xtest, bad_mean):
    cue = _cue(Xtest[2], model, "TS3")
    ok = rec.recover(model, cue, "TS3")
    assert ok.status == "ACCEPT" and np.isfinite(ok.repaired).all()              # the same cue is fine with the real model
    broken = copy.deepcopy(model)
    _, h = broken.missing_features("TS3")
    broken.mean[h[0]] = bad_mean                                                  # the standardized estimate stays finite; only the conversion to physical units overflows
    r = rec.recover(broken, cue, "TS3")
    assert r.status == "FLAG" and not r.accepted_replacement
    assert any("not finite in physical units" in s for s in r.reasons)
    assert r.repaired is None and not r.estimates                                  # nothing non-finite is handed out as a replacement
    assert r.score == pytest.approx(ok.score)                                      # the gate score itself was fine and is still reported


def test_an_accepted_result_never_contains_a_non_finite_missing_value(model, Xtest):
    for sensor in model.sensors:
        for i in range(0, len(Xtest), 17):
            r = rec.recover(model, _cue(Xtest[i], model, sensor), sensor)
            if r.status == "ACCEPT":
                assert np.isfinite(r.repaired).all() and all(np.isfinite([e.mean, e.std]).all() and e.std >= 0 for e in r.estimates)


# ------------------------------------------------------------------------------------------------ POST-HOC plausibility check: a pressure mean below minus one standard atmosphere
def _accepted_ps4_case(model, Xtest):
    for i in range(len(Xtest)):
        r = rec.recover(model, _cue(Xtest[i], model, "PS4"), "PS4")
        if r.status == "ACCEPT":
            return i, r
    pytest.skip("no accepted PS4 case in the synthetic test cycles")


def _with_estimated_mean(model, x, sensor, target):
    """A copy of the model whose estimate of `sensor`'s mean equals `target` (only the scaling of the HIDDEN mean feature moves: the observed cue, the ridge solution and the gate score are unchanged)."""
    base = rec.recover(model, _cue(x, model, sensor), sensor)
    im = model.names.index(f"{sensor}_mean")
    shifted = copy.deepcopy(model)
    shifted.mean[im] += target - base.estimates[0].mean
    return shifted


def test_a_pressure_mean_below_minus_one_atmosphere_is_flagged_with_a_reason_and_not_clamped(model, Xtest):
    i, base = _accepted_ps4_case(model, Xtest)
    low = _with_estimated_mean(model, Xtest[i], "PS4", -2.0)
    r = rec.recover(low, _cue(Xtest[i], low, "PS4"), "PS4")
    assert r.score == pytest.approx(base.score) and r.score <= r.threshold                 # the gate alone would have accepted it
    assert r.status == "FLAG" and not r.accepted_replacement
    assert any(rec.RANGE_REASON in s and "-2" in s for s in r.reasons)
    assert r.estimates[0].mean == pytest.approx(-2.0) and r.repaired[low.names.index("PS4_mean")] == pytest.approx(-2.0)   # reported as computed
    assert rec.PRESSURE_FLOOR_BAR == pytest.approx(-1.01325)


def test_a_slightly_negative_pressure_mean_is_not_excluded_by_the_check(model, Xtest):
    i, base = _accepted_ps4_case(model, Xtest)
    for target in (-0.5, -1.0, 0.0, 7.0):
        m = _with_estimated_mean(model, Xtest[i], "PS4", target)
        r = rec.recover(m, _cue(Xtest[i], m, "PS4"), "PS4")
        assert r.status == "ACCEPT" and not any(rec.RANGE_REASON in s for s in r.reasons), target


def test_the_pressure_check_applies_to_pressures_only_and_to_the_mean_only(model, Xtest):
    low = _with_estimated_mean(model, Xtest[2], "TS3", -50.0)                              # a temperature: no floor is claimed
    r = rec.recover(low, _cue(Xtest[2], low, "TS3"), "TS3")
    assert r.estimates[0].mean == pytest.approx(-50.0) and not any(rec.RANGE_REASON in s for s in r.reasons)
    for sensor in ("PS1", "PS2", "PS3", "PS5", "PS6"):                                     # every sensor in bar gets the same floor
        m = _with_estimated_mean(model, Xtest[2], sensor, -3.0)
        assert any(rec.RANGE_REASON in s for s in rec.recover(m, _cue(Xtest[2], m, sensor), sensor).reasons), sensor


@pytest.mark.skipif(not BUNDLE.exists(), reason="prepared demo bundle not present")
def test_the_real_ps4_example_is_flagged_for_two_reasons_and_ts3_is_unchanged():
    z = np.load(BUNDLE, allow_pickle=False)
    m = rec.RecoveryModel.from_arrays(z)
    X = z["heldout_X"]
    r4 = rec.recover(m, rec.cycle_cue(X[0], m.missing_features("PS4")[1]), "PS4")
    assert r4.status == "FLAG" and any("gate score" in s for s in r4.reasons) and any(rec.RANGE_REASON in s for s in r4.reasons) and r4.estimates[0].mean == pytest.approx(-5.2084, abs=1e-3)
    r3 = rec.recover(m, rec.cycle_cue(X[405], m.missing_features("TS3")[1]), "TS3")
    assert r3.status == "ACCEPT" and r3.reasons == ()


# ------------------------------------------------------------------------------------------------ traceability: model_id names the stored model, the policy names the decision rules
def test_the_result_names_the_decision_policy_separately_from_the_model(model, Xtest):
    i, base = _accepted_ps4_case(model, Xtest)
    low = _with_estimated_mean(model, Xtest[i], "PS4", -2.0)                 # same fitted memory and threshold apart from the scaling of the hidden mean
    v1 = rec.recover(low, _cue(Xtest[i], low, "PS4"), "PS4", policy=rec.POLICY_V1)
    v2 = rec.recover(low, _cue(Xtest[i], low, "PS4"), "PS4", policy=rec.POLICY_V2)
    default = rec.recover(low, _cue(Xtest[i], low, "PS4"), "PS4")
    assert (v1.policy, v2.policy, default.policy) == (rec.POLICY_V1, rec.POLICY_V2, rec.DEFAULT_POLICY) and rec.POLICY_V1 != rec.POLICY_V2
    assert v1.model_id == v2.model_id == low.model_id and v1.threshold == v2.threshold and v1.score == pytest.approx(v2.score)    # same stored model, same gate
    assert v1.status == "ACCEPT" and not any(rec.RANGE_REASON in r for r in v1.reasons)                                   # policy v1 has no pressure floor
    assert v2.status == "FLAG" and any(rec.RANGE_REASON in r for r in v2.reasons) and default.status == "FLAG"            # policy v2 does
    assert v1.estimates[0].mean == pytest.approx(v2.estimates[0].mean)                                                     # the estimator is identical
    assert rec.POLICY_V1 != low.model_id and "policy" not in low.config()                                                  # model_id / config describe parameters only


def test_an_unknown_policy_is_refused_and_early_flags_carry_the_policy(model, Xtest):
    with pytest.raises(rec.RecoveryInputError):
        rec.recover(model, _cue(Xtest[0], model, "TS3"), "TS3", policy="validity-v0")
    x = _cue(Xtest[0], model, "TS3")
    x[0] = np.nan
    r = rec.recover(model, x, "TS3", policy=rec.POLICY_V1)
    assert r.status == "FLAG" and r.policy == rec.POLICY_V1


def test_the_floor_reason_states_its_assumption(model, Xtest):
    i, _ = _accepted_ps4_case(model, Xtest)
    low = _with_estimated_mean(model, Xtest[i], "PS4", -2.0)
    r = rec.recover(low, _cue(Xtest[i], low, "PS4"), "PS4")
    text = " ".join(r.reasons)
    assert "assumed floor" in text and "assumption" in text and "gauge" in text and "not documented" in text
    assert "impossible" not in " ".join(x for x in r.reasons if rec.RANGE_REASON in x)           # never claims physical impossibility
