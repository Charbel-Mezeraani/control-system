"""Live demo: the proposal is computed and shown BEFORE the withheld measurements are read; reveal needs a prior proposal; the real TS3 and PS4 examples run offline from the bundle."""
import builtins
import json
import shutil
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

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_live")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=4)
    out = raw / "features.npz"
    data.extract_features(raw, out)
    feats = data.load_features(out)
    S = ev.Setup(feats, dict(CFG), 0)
    m = rec.RecoveryModel.from_setup(S)
    te = S.idx["test"]
    return m, {"X": feats["X"][te], "ids": te, "profile": feats["profile"][te]}, raw


@pytest.fixture(scope="module")
def synth(env):
    return env[0], env[1]                                                       # model and held-out store; no raw files


def test_the_truth_is_read_only_after_the_proposal_and_only_by_reveal(synth):
    s = ld.LiveSession(*synth)
    p = s.propose(3, ["TS3"], raw_dir=None, repeats=3)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose"]            # no truth read while the proposal is made
    assert np.isnan(p.cue[list(p.missing_features)]).all()                      # the function got NaN where the sensor is missing
    text = ld.render_proposal(p, s.model)
    truth = synth[1]["X"][3][list(p.missing_features)]
    assert not any(f"{v:.4f}" in text for v in truth) and "REVEAL" not in text
    rv = s.reveal(p)
    assert [e[0] for e in s.events if e[0] != "cue"] == ["propose", "reveal", "truth"]
    assert np.array_equal(rv.truth[list(p.missing_features)], truth) and np.isfinite(rv.rmse_ridge)


def test_reveal_without_a_proposal_from_this_session_is_refused(synth):
    a, b = ld.LiveSession(*synth), ld.LiveSession(*synth)
    p = a.propose(1, ["PS1"], repeats=1)
    with pytest.raises(RuntimeError):
        b.reveal(p)
    assert ("truth", 1) not in b.events


def test_the_proposal_object_does_not_carry_the_hidden_values(synth):
    s = ld.LiveSession(*synth)
    p = s.propose(7, ["FS1", "TS2"], repeats=1)
    hidden = list(p.missing_features)
    truth = synth[1]["X"][7][hidden]
    for name in p.__dataclass_fields__:
        v = getattr(p, name)
        if isinstance(v, np.ndarray):
            assert not np.any(np.isin(truth, v[np.isfinite(v)]))
    assert p.result.repaired is not None and not np.array_equal(p.result.repaired[hidden], truth)


def test_bad_selection_is_reported_not_crashed(synth):
    s = ld.LiveSession(*synth)
    with pytest.raises(ValueError):
        s.propose(10 ** 6, ["TS3"])
    with pytest.raises(rec.RecoveryInputError):
        s.propose(0, ["XX"])


@pytest.mark.skipif(not ld.BUNDLE.exists(), reason="prepared demo bundle not present")
def test_real_ts3_and_ps4_examples_run_offline_and_print_the_decision_before_the_reveal(capsys):
    assert ld.main(["--no-raw"]) == 0
    out = capsys.readouterr().out
    assert out.count("3. REVEAL") == 2
    first, second = out.split("LIVE RECOVERY")[1:3]
    assert first.index("-> ACCEPT") < first.index("3. REVEAL") and "TS3" in first and "measured mean 39.2288" in first.split("3. REVEAL")[1] and "39.2288" not in first.split("3. REVEAL")[0]
    assert second.index("-> FLAG") < second.index("3. REVEAL") and "PS4" in second and "NOT as an accepted replacement" in second.split("3. REVEAL")[0]


@pytest.mark.skipif(not ld.BUNDLE.exists(), reason="prepared demo bundle not present")
def test_pause_stops_before_the_reveal(monkeypatch, capsys):
    seen = {}

    def fake_input(prompt=""):
        seen["out"] = capsys.readouterr().out
        return ""
    monkeypatch.setattr("builtins.input", fake_input)
    assert ld.main(["--no-raw", "--preset", "ps4_failure", "--pause"]) == 0
    assert "-> FLAG" in seen["out"] and "REVEAL" not in seen["out"] and "measured mean" not in seen["out"]
    assert "3. REVEAL" in capsys.readouterr().out


@pytest.mark.skipif(not ld.BUNDLE.exists(), reason="prepared demo bundle not present")
def test_a_custom_cycle_and_two_sensors_from_the_command_line(capsys):
    assert ld.main(["--no-raw", "--cycle", "100", "--sensors", "FS1", "TS2"]) == 0
    out = capsys.readouterr().out
    assert "Sensor(s) FS1, TS2" in out and "3. REVEAL" in out
    assert ld.main(["--no-raw", "--cycle", "100", "--sensors", "NOPE"]) == 2


# ------------------------------------------------------------------------------------------------ raw-enabled path: hidden sensors are untouched until the reveal
class _OpenSpy:
    """Records every raw sensor file that open() is asked for, independently of the demo's own event log."""

    def __init__(self, monkeypatch, raw_dir):
        self.raw_dir, self.names, self._open = Path(raw_dir).resolve(), [], builtins.open
        monkeypatch.setattr(builtins, "open", self)

    def __call__(self, file, *a, **k):
        try:
            f = Path(file).resolve()
            if f.parent == self.raw_dir and f.suffix == ".txt":
                self.names.append(f.stem)
        except (TypeError, OSError):
            pass
        return self._open(file, *a, **k)


def test_raw_proposal_opens_only_the_observed_sensors_and_the_hidden_ones_only_at_reveal(env, monkeypatch):
    model, store, raw = env
    s = ld.LiveSession(model, store)
    spy = _OpenSpy(monkeypatch, raw)
    hidden = ["TS3", "FS1"]
    p = s.propose(3, hidden, raw_dir=raw, repeats=2)
    assert p.raw_dir == raw and "raw" in p.source
    assert sorted(spy.names) == sorted(x for x in model.sensors if x not in hidden)      # exactly the observed sensors, each once
    assert not set(hidden) & set(spy.names) and ("truth", 3) not in s.events and ("reveal", 3) not in s.events
    n_before = len(spy.names)
    rv = s.reveal(p)
    assert sorted(spy.names[n_before:]) == sorted(hidden) and rv.raw_check is not None and rv.raw_check < 1e-9


def test_a_corrupted_hidden_raw_file_cannot_change_the_proposal_and_is_only_read_at_reveal(env, tmp_path, monkeypatch):
    model, store, raw = env
    clean = ld.LiveSession(model, store).propose(5, ["TS3", "PS4"], raw_dir=raw, repeats=1)
    poisoned = tmp_path / "raw"
    shutil.copytree(raw, poisoned)
    for s_ in ("TS3", "PS4"):
        (poisoned / f"{s_}.txt").write_text("this is not data\n" * len(store["X"]) * 2, encoding="utf-8")       # a garbage line for every cycle
    sess = ld.LiveSession(model, store)
    spy = _OpenSpy(monkeypatch, poisoned)
    p = sess.propose(5, ["TS3", "PS4"], raw_dir=poisoned, repeats=1)               # would raise if the hidden files were parsed
    assert not {"TS3", "PS4"} & set(spy.names)
    assert p.raw_dir == poisoned and p.result.status == clean.result.status and p.result.score == clean.result.score
    assert np.array_equal(p.result.repaired, clean.result.repaired) and np.array_equal(p.cue, clean.cue, equal_nan=True)
    rv = sess.reveal(p)                                                              # only the reveal touches them, and a bad file does not stop the reveal
    assert {"TS3", "PS4"} & set(spy.names) and np.isnan(rv.raw_check) and np.isfinite(rv.rmse_ridge)
    assert "could not be read" in ld.render_reveal(p, rv, model)


def test_the_recovery_function_receives_the_cue_computed_from_the_observed_raw_samples(env, monkeypatch):
    model, store, raw = env
    seen = []
    real = ld.recover
    monkeypatch.setattr(ld, "recover", lambda m, x, mask: (seen.append((np.array(x), tuple(mask))), real(m, x, mask))[1])
    s = ld.LiveSession(model, store)
    p = s.propose(8, ["VS1"], raw_dir=raw, repeats=2)
    h = list(p.missing_features)
    obs = np.setdiff1d(np.arange(model.p), h)
    assert seen and all(np.isnan(x[h]).all() and np.isfinite(x[obs]).all() and mask == ("VS1",) for x, mask in seen)
    assert all(np.array_equal(x, p.cue, equal_nan=True) for x, _ in seen)
    raw_obs = ld.cue_from_raw(ld.read_raw_cycle(raw, [x for x in model.sensors if x != "VS1"], int(store["ids"][8])), model.names)
    assert np.array_equal(p.cue, raw_obs, equal_nan=True)                           # the actual cue is the raw-derived one, not the saved vector
    assert p.timing["feature_prep_check"] < 1e-9                                      # and it agrees with the saved observed features


def test_timing_labels_say_what_was_timed(env):
    model, store, raw = env
    s = ld.LiveSession(model, store)
    text = ld.render_proposal(s.propose(2, ["PS2"], raw_dir=raw, repeats=3), model)
    assert "disk reading EXCLUDED" in text and "reading the raw files from disk took" in text and "not counted" in text
    assert "raw reading and feature preparation EXCLUDED" in text and "cue source: computed from the raw 60 s samples of the 13 observed sensors" in text
    assert "REVEAL" not in text
    saved = ld.render_proposal(s.propose(2, ["PS2"], raw_dir=None, repeats=3), model)
    assert "feature preparation: not timed" in saved and "cue source: saved features" in saved and "disk reading" not in saved


def test_unavailable_raw_files_fall_back_to_the_saved_features_and_say_so(env, tmp_path):
    model, store, _ = env
    s = ld.LiveSession(model, store)
    missing_dir = s.propose(4, ["TS1"], raw_dir=tmp_path / "nope", repeats=1)
    empty_dir = s.propose(4, ["TS1"], raw_dir=tmp_path, repeats=1)                    # exists but holds no sensor files
    assert missing_dir.raw_dir is None and empty_dir.raw_dir is None and "saved features" in empty_dir.source
    assert "raw path failed" in ld.render_proposal(empty_dir, model) and np.array_equal(missing_dir.cue, empty_dir.cue, equal_nan=True)
    assert s.reveal(empty_dir).raw_check is None


@pytest.mark.skipif(not (ld.BUNDLE.exists() and ld.RAW_DIR.is_dir()), reason="needs the demo bundle and the raw UCI files")
@pytest.mark.parametrize("preset,want", [("typical_accepted", "ACCEPT"), ("ps4_failure", "FLAG")])
def test_real_presets_with_raw_data_keep_the_saved_decisions_and_never_open_the_hidden_file_early(preset, want, monkeypatch):
    model, store = ld.load_bundle()
    s = ld.LiveSession(model, store)
    cycle, sensors = ld.PRESETS[preset]
    spy = _OpenSpy(monkeypatch, ld.RAW_DIR)
    p = s.propose(cycle, sensors, raw_dir=ld.RAW_DIR, repeats=2)
    assert not set(sensors) & set(spy.names) and len(spy.names) == 13
    saved = json.loads((ROOT / "results" / "demo_case.json").read_text(encoding="utf-8"))["cases"][preset]["keys"]["centroid"]
    assert p.result.status == want and p.result.score == pytest.approx(saved["score"], abs=1e-6) and p.timing["feature_prep_check"] < 1e-8
    assert s.reveal(p).rmse_ridge == pytest.approx(saved["rmse_hidden"]["masked_ridge"], abs=1e-6)


def test_saved_transcripts_name_the_decision_policy_and_state_the_floor_as_an_assumption():
    root = Path(__file__).resolve().parents[1] / "results"
    for name in ("typical_accepted", "ps4_failure"):
        t = (root / f"live_demo_transcript_{name}.txt").read_text(encoding="utf-8")
        assert "decision policy validity-v2+assumed-pressure-floor" in t and "ASSUMPTION" in t and "not a guaranteed limit" in t
    t = (root / "live_demo_transcript_ps4_failure.txt").read_text(encoding="utf-8")
    assert "assumed floor" in t and "assumption: gauge sensor at standard atmosphere" in t and "impossible" not in t.split("FLAG:")[1].split("\n")[0]
