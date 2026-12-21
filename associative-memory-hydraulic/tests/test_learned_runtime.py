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
def rawdir(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_learned")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=6)
    data.extract_features(raw, raw / "features.npz")
    return raw


@pytest.fixture(scope="module")
def feats(rawdir):
    return data.load_features(rawdir / "features.npz")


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


def _store(feats, S):
    te = S.idx["test"]
    return {"X": np.array(feats["X"][te], float), "ids": te, "profile": feats["profile"][te]}


def test_the_demo_proposes_both_estimates_before_the_reveal_from_the_same_masked_cue(model, feats, S):
    s = _session(model, feats, S)
    p = s.propose(3, ["TS3"], raw_dir=None, repeats=2)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose"]                # no truth read while both estimates exist
    direct = rec.learned_estimate(model, p.cue, ["TS3"])                            # the very cue recover() received: hidden features NaN
    assert p.learned is not None and (p.learned.mean, p.learned.std) == (direct.mean, direct.std)
    assert np.isnan(p.cue[list(p.missing_features)]).all()
    before = ld.render_proposal(p, s.model)
    assert "RIDGE - the live proposal" in before and f"-> {p.result.status}" in before
    assert "TRAINED NEURAL MEMORY" in before and "NO ACCEPT / FLAG decision" in before and f"{p.learned.mean:.4f}" in before and model.learned_id in before
    assert "REVEAL" not in before and "error" not in before.split("TRAINED NEURAL MEMORY")[1].split("[Enter]")[0].lower().replace("error-correction", "")
    truth = s.heldout._X[3][list(p.missing_features)]
    assert not any(f"{v:.4f}" in before for v in truth)
    rv = s.reveal(p)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose", "reveal", "truth"]
    assert rv.learned is p.learned and np.isfinite(rv.learned_rmse)                   # the reveal scores the estimate that was already on screen; it does not recompute it
    after = ld.render_reveal(p, rv, s.model)
    h = list(p.missing_features)
    im = model.names.index("TS3_mean")
    assert f"(error {p.result.estimates[0].mean - rv.truth[im]:+.4f})" in after and f"(error {p.learned.mean - rv.truth[im]:+.4f})" in after     # each method's error after Enter
    assert f"hidden-feature RMSE {rv.learned_rmse:.3f}" in after and f"{rv.rmse_ridge:.3f}" in after and "TESTED COMPARISON, not the live decision" in after


def test_changing_the_hidden_value_cannot_change_either_estimate_shown_before_enter(model, feats, S):
    store = _store(feats, S)
    base = ld.LiveSession(model, store).propose(3, ["TS3"], raw_dir=None, repeats=1)
    h = list(base.missing_features)
    for filler in (1e9, -7.5, np.inf, np.nan):
        other = {**store, "X": store["X"].copy()}
        other["X"][3, h] = filler                                                     # anything at all in the saved truth of that cycle
        p = ld.LiveSession(model, other).propose(3, ["TS3"], raw_dir=None, repeats=1)
        assert np.array_equal(p.cue, base.cue, equal_nan=True)
        assert (p.result.status, p.result.score, p.result.reasons) == (base.result.status, base.result.score, base.result.reasons)
        assert np.array_equal(p.result.repaired, base.result.repaired) and p.result.estimates == base.result.estimates
        assert (p.learned.mean, p.learned.std) == (base.learned.mean, base.learned.std) and np.array_equal(p.learned.repaired, base.learned.repaired)
        assert ld.render_proposal(p, model).replace(f"{p.timing['inference_median_ms']:.3f}", "T").replace(f"{p.timing['inference_first_ms']:.3f}", "T") == \
            ld.render_proposal(base, model).replace(f"{base.timing['inference_median_ms']:.3f}", "T").replace(f"{base.timing['inference_first_ms']:.3f}", "T")


def test_no_hidden_file_is_opened_before_enter_and_a_corrupted_hidden_file_changes_neither_estimate(model, feats, S, rawdir, tmp_path, monkeypatch):
    import builtins
    import shutil
    opened = []
    real_open = builtins.open

    def spy(file, *a, **k):
        try:
            f = Path(file).resolve()
            if f.suffix == ".txt" and f.parent in (rawdir.resolve(), (tmp_path / "poisoned").resolve()):
                opened.append(f.stem)
        except (TypeError, OSError):
            pass
        return real_open(file, *a, **k)
    clean = ld.LiveSession(model, _store(feats, S)).propose(5, ["TS3"], raw_dir=rawdir, repeats=1)
    shutil.copytree(rawdir, tmp_path / "poisoned")
    (tmp_path / "poisoned" / "TS3.txt").write_text("this is not data\n" * 600, encoding="utf-8")
    monkeypatch.setattr(builtins, "open", spy)
    sess = ld.LiveSession(model, _store(feats, S))
    p = sess.propose(5, ["TS3"], raw_dir=tmp_path / "poisoned", repeats=1)            # would raise if the hidden file were parsed
    assert "TS3" not in opened and sorted(opened) == sorted(x for x in model.sensors if x != "TS3")      # exactly the observed sensors, nothing else
    assert p.learned is not None and ("truth", 5) not in sess.events and ("reveal", 5) not in sess.events
    assert (p.learned.mean, p.learned.std) == (clean.learned.mean, clean.learned.std) and p.result.estimates == clean.result.estimates and p.result.status == clean.result.status
    n = len(opened)
    sess.reveal(p)
    assert opened[n:] == ["TS3"]                                                       # the hidden file is first opened by the reveal, after Enter


def test_the_ridge_decision_is_unchanged_by_the_trained_candidate_in_the_demo(model, feats, S):
    plain = rec.RecoveryModel.from_setup(S)
    for cyc, sensors in ((3, ["TS3"]), (7, ["PS4"]), (11, ["FS1"]), (13, ["FS1", "TS2"])):
        a = ld.LiveSession(model, _store(feats, S)).propose(cyc, sensors, raw_dir=None, repeats=1)
        b = ld.LiveSession(plain, _store(feats, S)).propose(cyc, sensors, raw_dir=None, repeats=1)
        direct = rec.recover(model, a.cue, sensors)
        for x in (b.result, direct):
            assert (a.result.status, a.result.reasons, a.result.score, a.result.threshold, a.result.policy, a.result.model_id) == (x.status, x.reasons, x.score, x.threshold, x.policy, x.model_id)
            assert a.result.estimates == x.estimates and np.array_equal(a.result.repaired, x.repaired)
        assert b.learned is None and (a.learned is None) == (len(sensors) != 1)
        text = ld.render_proposal(a, model)
        assert f"-> {a.result.status}" in text and a.result.status_text in text
    two = ld.LiveSession(model, _store(feats, S)).propose(13, ["FS1", "TS2"], raw_dir=None, repeats=1)
    assert "not available here" in ld.render_proposal(two, model)                    # two missing sensors: said plainly, not hidden


def test_an_invalid_trained_estimate_is_labelled_invalid_before_and_after_enter_not_hidden_or_clamped(model, feats, S):
    bad = copy.deepcopy(model)
    j = bad.sensors.index("TS3")
    bad.learned["W"][j][1, :] = -1e6
    s = ld.LiveSession(bad, _store(feats, S))
    p = s.propose(3, ["TS3"], raw_dir=None, repeats=1)
    assert p.learned.std < 0 and not p.learned.std_nonnegative
    before = ld.render_proposal(p, bad)
    assert "INVALID: negative standard deviation (shown as computed, not clamped)" in before and f"{p.learned.std:.4f}" in before
    assert p.result.status == ld.LiveSession(model, _store(feats, S)).propose(3, ["TS3"], raw_dir=None, repeats=1).result.status      # the ridge decision does not look at it
    after = ld.render_reveal(p, s.reveal(p), bad)
    assert "INVALID: negative standard deviation" in after
    bad.learned["W"][j][0, 0] = np.inf
    p2 = ld.LiveSession(bad, _store(feats, S)).propose(3, ["TS3"], raw_dir=None, repeats=1)
    assert not p2.learned.finite and "INVALID: non-finite estimate" in ld.render_proposal(p2, bad)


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


def test_the_eight_cycle_replay_and_the_saved_ridge_decisions_are_unchanged_by_the_candidate_in_the_proposal():
    model_, store = ld.load_bundle()
    text = ld.replay(ld.LiveSession(model_, store), out=lambda *_: None)
    assert text.strip() == (ROOT / "results" / "live_demo_replay.txt").read_text(encoding="utf-8").strip()      # same decisions, proposals and errors as the saved replay
    rows = ld.replay_rows(ld.LiveSession(model_, store))
    assert [r["status"] for r in rows] == ["FLAG"] + ["ACCEPT"] * 7
    for name, want in (("typical_accepted", "ACCEPT"), ("ps4_failure", "FLAG")):
        cyc, sensors = ld.PRESETS[name]
        p = ld.LiveSession(model_, store).propose(cyc, sensors, raw_dir=None, repeats=1)
        assert p.result.status == want and p.learned is not None and p.learned.learned_id == model_.learned_id
