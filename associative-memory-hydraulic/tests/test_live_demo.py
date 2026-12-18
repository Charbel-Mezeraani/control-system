"""Live demo: the proposal is computed and shown BEFORE the withheld measurements are read; reveal needs a prior proposal; the real TS3 and PS4 examples run offline from the bundle."""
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

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw_live")
    data.make_synthetic_raw(raw, cycles=300, samples=15, seed=4)
    out = raw / "features.npz"
    data.extract_features(raw, out)
    feats = data.load_features(out)
    S = ev.Setup(feats, dict(CFG), 0)
    m = rec.RecoveryModel.from_setup(S)
    te = S.idx["test"]
    return m, {"X": feats["X"][te], "ids": te, "profile": feats["profile"][te]}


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
