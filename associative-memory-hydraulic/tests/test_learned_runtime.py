"""The trained observed-to-hidden readout as a TESTED COMPARISON at run time (src/recovery.py::learned_estimate, demo reveal and replay): trained from the stored TRAIN keys, chosen on VALIDATION cycles,
stored in the model, never refitted, never reading a hidden value, never part of the decision. Synthetic stand-in cycles; the saved real bundle is checked at the end."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))

import data  # noqa: E402
import evaluate as ev  # noqa: E402
import live_demo as ld  # noqa: E402
import recovery as rec  # noqa: E402
from masked_learning import fit_choice, learned_identity, masked_associations, train_error_correction  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def feats(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_learned")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=6)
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
    return rec.RecoveryModel.from_setup(S, learned=True)


@pytest.fixture(scope="module")
def cycle(feats, S):
    return np.array(feats["X"][S.idx["test"][3]], float)


def _cue(model, x, sensor):
    return rec.cycle_cue(x, model.missing_features(sensor)[1])


def test_the_weights_are_what_the_error_correction_rule_learns_from_the_stored_train_keys(model):
    L = model.learned
    assert L["W"].shape == (14, 2, 26) and L["sensors"] == model.sensors and L["eta"] in CFG["eta_grid"]
    for i, sensor in enumerate(model.sensors[:4] + model.sensors[-1:]):
        j = model.sensors.index(sensor)
        h = model.missing_features(sensor)[1]
        obs = np.setdiff1d(np.arange(model.p), h)
        U, V = masked_associations(model.A, obs, h)
        W = train_error_correction(U, V, L["eta"], (0, L["epochs"]))[0][L["epochs"]]
        assert np.array_equal(L["W"][j], W), sensor                                   # reproducible from the stored keys and the two settings alone


def test_the_identity_is_reproducible_and_changes_with_the_weights(model, tmp_path):
    L = model.learned
    assert model.learned_id == learned_identity(model.A, L["eta"], L["epochs"], L["W"])
    other = copy.deepcopy(model)
    other.learned["W"] = other.learned["W"] + 1e-9
    assert other.learned_id != model.learned_id
    path = tmp_path / "m.npz"
    model.save(path)
    back = rec.RecoveryModel.load(path)
    assert back.learned_id == model.learned_id and np.array_equal(back.learned["W"], L["W"]) and back.model_id == model.model_id   # the ridge identity does not depend on the readouts


def test_the_stopping_choice_uses_validation_cycles_only(S):
    """The learning rate and the epoch are a function of the validation cycles and the stored keys: replacing every TEST cycle by random numbers changes nothing."""
    ch = fit_choice(S, CFG["eta_grid"])
    S2 = copy.copy(S)
    S2.Z = dict(S.Z)
    S2.Z["test"] = np.random.default_rng(0).normal(size=S.Z["test"].shape) * 50
    ch2 = fit_choice(S2, CFG["eta_grid"])
    assert (ch["eta"], ch["epochs"], ch["val_rmse_lms"]) == (ch2["eta"], ch2["epochs"], ch2["val_rmse_lms"])
    assert ch["grid"] == ch2["grid"]


def test_a_hidden_value_cannot_change_the_trained_estimate_and_observed_readings_pass_through(model, cycle):
    cue = _cue(model, cycle, "TS3")
    h = model.missing_features("TS3")[1]
    base = rec.learned_estimate(model, cue, "TS3")
    for filler in (1e9, -5.0, float(cycle[h][0]), np.inf):
        c2 = cue.copy()
        c2[h] = filler                                                              # anything at all where the sensor is missing
        e2 = rec.learned_estimate(model, c2, "TS3")
        assert (e2.mean, e2.std) == (base.mean, base.std)
    obs = np.setdiff1d(np.arange(model.p), h)
    assert np.array_equal(base.repaired[obs], cycle[obs]) and np.array_equal(base.repaired[h], [base.mean, base.std])
    assert not np.shares_memory(cue, base.repaired) and np.isnan(cue[h]).all()      # the caller's cue is untouched


def test_recover_and_its_decision_are_unchanged_by_the_presence_of_the_trained_readouts(model, S, cycle):
    plain = rec.RecoveryModel.from_setup(S)                                         # the same fitted ridge and gate, no readouts
    for sensor in ("TS3", "PS4", "FS1"):
        cue = _cue(model, cycle, sensor)
        a, b = rec.recover(model, cue, sensor), rec.recover(plain, cue, sensor)
        assert (a.status, a.reasons, a.score, a.threshold, a.policy, a.model_id) == (b.status, b.reasons, b.score, b.threshold, b.policy, b.model_id)
        assert a.estimates == b.estimates and np.array_equal(a.repaired, b.repaired) and a.config == b.config
    assert model.model_id == plain.model_id


def test_the_trained_estimate_has_no_gate_and_invalid_values_are_reported_not_clamped(model, cycle):
    bad = copy.deepcopy(model)
    j = bad.sensors.index("TS3")
    bad.learned["W"][j][1, :] = -1e6                                                # make the standard-deviation row hugely negative
    cue = _cue(bad, cycle, "TS3")
    e = rec.learned_estimate(bad, cue, "TS3")
    assert e.std < 0 and not e.std_nonnegative and e.finite                         # reported as computed: no clamp, no silent repair
    assert e.std == float(bad.to_physical(bad.missing_features("TS3")[1], bad.learned["W"][j] @ ((cue[np.isfinite(cue)] - bad.mean[np.isfinite(cue)]) / bad.std[np.isfinite(cue)]))[1])
    r = rec.recover(bad, cue, "TS3")                                                # the live decision does not look at the readouts at all
    assert r.status == rec.recover(model, cue, "TS3").status and r.estimates == rec.recover(model, cue, "TS3").estimates
    bad.learned["W"][j][0, 0] = np.inf
    assert not rec.learned_estimate(bad, cue, "TS3").finite
    assert "not the live decision" in e.label and "ridge estimate only" in e.label


def test_the_trained_readout_exists_for_one_missing_sensor_only(model, S, cycle):
    cue2 = rec.cycle_cue(cycle, model.missing_features(["TS3", "PS4"])[1])
    assert rec.learned_estimate(model, cue2, ["TS3", "PS4"]) is None
    assert rec.learned_estimate(rec.RecoveryModel.from_setup(S), _cue(model, cycle, "TS3"), "TS3") is None      # a model without readouts
    with pytest.raises(rec.RecoveryInputError):
        rec.learned_estimate(model, cycle[:5], "TS3")
    with pytest.raises(rec.RecoveryInputError):
        rec.learned_estimate(model, _cue(model, cycle, "TS3"), "NOPE")


def _session(model, feats, S):
    te = S.idx["test"]
    return ld.LiveSession(model, {"X": feats["X"][te], "ids": te, "profile": feats["profile"][te]})


def test_the_demo_shows_the_trained_comparison_only_after_the_reveal_and_computes_it_from_the_cue(model, feats, S):
    s = _session(model, feats, S)
    p = s.propose(3, ["TS3"], raw_dir=None, repeats=2)
    before = ld.render_proposal(p, s.model)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose"]                # no truth read while the proposal exists
    rv = s.reveal(p)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose", "reveal", "truth"]
    direct = rec.learned_estimate(model, p.cue, ["TS3"])                            # the NaN cue the ridge saw: identical result without any truth
    assert (rv.learned.mean, rv.learned.std) == (direct.mean, direct.std) and rv.learned_rmse is not None
    assert f"{direct.mean:.4f}" not in before and "TESTED COMPARISON" not in before
    after = ld.render_reveal(p, rv, s.model)
    assert "TESTED COMPARISON, not the live decision" in after and model.learned_id in after and f"decision was {p.result.status}" in after
    assert p.result.status in after.split("TESTED COMPARISON")[1]                  # it says whose decision the status is


def test_the_replay_uses_the_actual_recover_path_and_says_what_it_is(model, feats, S):
    s = _session(model, feats, S)
    text = ld.replay(s, out=lambda *_: None, cycles=(0, 10, 20, 30))
    assert "OFFLINE REPLAY" in text and "not real-time, not closed-loop control" in text and "fixed in advance" in text
    rows = [ln for ln in text.splitlines() if ln[:5].strip().isdigit()]
    assert len(rows) == 4
    for i, (ln, cyc) in enumerate(zip(rows, (0, 10, 20, 30))):
        sensor = model.sensors[(5 * i) % 14]
        want = rec.recover(model, rec.cycle_cue(feats["X"][S.idx["test"][cyc]], model.missing_features(sensor)[1]), sensor)
        assert sensor in ln and want.status in ln


def test_the_saved_real_bundle_carries_the_validation_selected_readouts_and_the_ridge_is_unchanged():
    path = ROOT / "results" / "live_demo_bundle.npz"
    if not path.exists():
        pytest.skip("bundle not built")
    m, _ = ld.load_bundle(path)
    assert m.model_id == "a3ce3e3ce898"                                             # the ridge model of the earlier transcripts and report
    assert m.learned is not None and (m.learned["eta"], m.learned["epochs"]) == (0.1, 30) and m.learned_id == "d7cfe6285020"
    sel = __import__("pandas").read_csv(ROOT / "results" / "masked_learning_selection.csv")
    row = sel[(sel.seed == 0) & (sel.split == "random")].iloc[0]
    assert (row.eta, row.epochs) == (m.learned["eta"], m.learned["epochs"])         # the same choice as the saved five-seed experiment
