"""Live demo: compute a recovery proposal for a held-out measured cycle with a simulated sensor outage, THEN reveal what was hidden. Runs offline.

    python demo/live_demo.py                              # both prepared examples: TS3 (accepted) and PS4 (flagged failure)
    python demo/live_demo.py --pause                      # stop before the reveal; press Enter to reveal
    python demo/live_demo.py --cycle 100 --sensors FS1 TS2    # any held-out test cycle, one or two missing sensors
    python demo/live_demo.py --interactive                # choose cycle and sensors during the talk
    python demo/live_demo.py --save                       # also write results/live_demo_transcript_<name>.txt (the offline fallback)
    python demo/live_demo.py --rebuild                    # rebuild results/live_demo_bundle.npz from data/processed/features.npz

The model is the prepared bundle results/live_demo_bundle.npz (seed 0, ordinary split): scaler and stored patterns from TRAINING cycles, ridge lambda and the gate threshold from
VALIDATION cycles, plus the TEST cycles' 28 physical-unit features. recover() receives only the cue (the missing features are NaN) and the mask; the hidden measured values are read
from the held-out store only inside reveal(), after the proposal has been computed and printed.

The outage is SIMULATED on a measured cycle. The estimate is a 60-second mean and standard deviation, not a waveform, and the result is a supervisory proposal, not a tested controller.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                        # our own code folder, added explicitly because -I removes the script folder from the path

import numpy as np  # noqa: E402

from recovery import UNITS, RecoveryModel, RecoveryResult, chapter2_comparison, cycle_cue, recover  # noqa: E402

BUNDLE = ROOT / "results" / "live_demo_bundle.npz"
FEATURES = ROOT / "data" / "processed" / "features.npz"
RAW_DIR = ROOT / "data" / "raw" / "extracted"
PRESETS = {"typical_accepted": (405, ["TS3"]), "ps4_failure": (0, ["PS4"])}       # test-cycle index and sensor of the saved cases (results/demo_case.json, seed 0, ordinary split)
METHOD_LABELS = [("zero_fill", "zero fill (training mean)"), ("nearest_prototype", "nearest stored pattern"), ("correlation", "correlation memory  B A^T"),
                 ("pseudo_inverse", "pseudo-inverse memory  B A^+"), ("error_correction", "error-correction memory"), ("masked_ridge", "mask-aware ridge  <- the proposal")]


# -------------------------------------------------------------------------------------------------- the prepared bundle
def build_bundle(path: Path = BUNDLE, features: Path = FEATURES, seed: int = 0) -> Path:
    """Fit the model on training cycles (lambda and threshold on validation cycles) and store it with the held-out TEST cycles' physical-unit features."""
    from data import load_features
    from evaluate import Setup
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    feats = load_features(features)
    S = Setup(feats, cfg, seed, "random")
    model = RecoveryModel.from_setup(S)
    te = S.idx["test"]
    np.savez_compressed(path, names=np.array(model.names), sensors=np.array(model.sensors), mean=model.mean, std=model.std, A=model.A, P=model.P, lam=model.lam, tau=model.tau,
                        meta=np.array(json.dumps(model.meta)), heldout_X=feats["X"][te], heldout_ids=te, heldout_profile=feats["profile"][te])
    return path


def load_bundle(path: Path = BUNDLE) -> tuple[RecoveryModel, dict]:
    z = np.load(path, allow_pickle=False)
    return RecoveryModel.from_arrays(z), {"X": np.array(z["heldout_X"], float), "ids": np.array(z["heldout_ids"]), "profile": np.array(z["heldout_profile"])}


# -------------------------------------------------------------------------------------------------- held-out store, session
class HeldOut:
    """The held-out measured cycles. cue() hands out a cycle with the missing features withheld; truth() is the only way to the withheld values and every call is logged."""

    def __init__(self, store: dict, log: list):
        self._X, self.ids, self._profile, self._log = store["X"], store["ids"], store["profile"], log

    def __len__(self) -> int:
        return len(self._X)

    def cue(self, cycle: int, feats) -> np.ndarray:
        self._log.append(("cue", cycle))
        return cycle_cue(self._X[cycle], feats)

    def truth(self, cycle: int) -> np.ndarray:
        self._log.append(("truth", cycle))
        return self._X[cycle].copy()

    def condition(self, cycle: int) -> dict:                                   # the cycle's condition label: never an input to recovery
        c = self._profile[cycle]
        return {"cooler": int(c[0]), "valve": int(c[1]), "pump": int(c[2]), "accumulator": int(c[3]), "stable": int(c[4])}


@dataclass(frozen=True)
class Proposal:
    """Everything known BEFORE the reveal. It holds the cue (hidden features are NaN) and the recovery result; it has no field for the measured values of the missing sensors."""
    cycle: int
    dataset_cycle: int
    sensors: tuple
    missing_features: tuple
    cue: np.ndarray
    result: RecoveryResult
    unusual: tuple                                   # the observed readings farthest from the training mean: (feature, value, unit, standardized)
    timing: dict


@dataclass(frozen=True)
class Reveal:
    truth: np.ndarray
    rmse_ridge: float                                # standardized hidden-feature RMSE of the proposal
    rows: tuple                                      # (method key, estimate in physical units for each missing feature, standardized hidden-feature RMSE)
    condition: dict


class LiveSession:
    def __init__(self, model: RecoveryModel, store: dict):
        self.model, self.events = model, []
        self.heldout = HeldOut(store, self.events)
        self._issued: set = set()

    def propose(self, cycle: int, sensors, raw_dir: Path | None = None, repeats: int = 100) -> Proposal:
        if not 0 <= cycle < len(self.heldout):
            raise ValueError(f"held-out cycle must be in 0..{len(self.heldout) - 1}, got {cycle}")
        names, h = self.model.missing_features(sensors)
        cue = self.heldout.cue(cycle, h)
        timing = self._time(cycle, names, cue, raw_dir, repeats)
        self.events.append(("propose", cycle))
        result = recover(self.model, cue, list(names))
        p = Proposal(cycle, int(self.heldout.ids[cycle]), names, tuple(int(i) for i in h), cue, result, self._unusual(cue), timing)
        self._issued.add(id(p))
        return p

    def reveal(self, p: Proposal) -> Reveal:
        if id(p) not in self._issued:
            raise RuntimeError("reveal() needs a proposal from this session: compute and show the proposal first")
        self.events.append(("reveal", p.cycle))
        truth = self.heldout.truth(p.cycle)
        h = np.array(p.missing_features)
        m = self.model
        zt = (truth[h] - m.mean[h]) / m.std[h]
        comp = chapter2_comparison(m, p.cue, list(p.sensors))
        rows = tuple((k, m.to_physical(h, comp[k]), float(np.sqrt(np.mean((comp[k] - zt) ** 2)))) for k, _ in METHOD_LABELS)
        rmse = float(np.sqrt(np.mean(((p.result.repaired[h] - truth[h]) / m.std[h]) ** 2))) if p.result.repaired is not None else float("nan")
        return Reveal(truth, rmse, rows, self.heldout.condition(p.cycle))

    def _unusual(self, cue: np.ndarray, n: int = 4) -> tuple:
        m = self.model
        obs = np.flatnonzero(np.isfinite(cue))
        z = (cue[obs] - m.mean[obs]) / m.std[obs]
        top = obs[np.argsort(-np.abs(z))[:n]]
        return tuple((m.names[i], float(cue[i]), UNITS.get(m.names[i].rsplit("_", 1)[0], ""), float((cue[i] - m.mean[i]) / m.std[i])) for i in top)

    def _time(self, cycle: int, names, cue, raw_dir, repeats) -> dict:
        """Feature preparation (60 s of raw samples -> 28 features, only if the raw files are present) and inference (recover) are timed separately."""
        t = {"feature_prep_ms": None, "feature_prep_check": None}
        if raw_dir is not None and Path(raw_dir).is_dir():
            try:
                raw = read_raw_cycle(Path(raw_dir), self.model.sensors, int(self.heldout.ids[cycle]))
                t0 = time.perf_counter()
                f = features_from_raw(raw, self.model.sensors)
                t["feature_prep_ms"] = (time.perf_counter() - t0) * 1e3
                t["feature_prep_check"] = float(np.max(np.abs(f - self.heldout._X[cycle])))    # does the live feature path agree with the stored features?
            except (OSError, ValueError, StopIteration):
                pass
        runs = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            recover(self.model, cue, list(names))
            runs.append((time.perf_counter() - t0) * 1e3)
        t.update(inference_first_ms=runs[0], inference_median_ms=float(np.median(runs)), inference_repeats=len(runs))
        return t


def read_raw_cycle(raw_dir: Path, sensors, row: int) -> dict:
    """The 60 s raw samples of ONE cycle (one line per sensor file). Reading the file is setup, not timed."""
    out = {}
    for s in sensors:
        with open(raw_dir / f"{s}.txt", encoding="utf-8") as f:
            out[s] = np.array(next(islice(f, row, row + 1)).split(), dtype=float)
    return out


def features_from_raw(raw: dict, sensors) -> np.ndarray:
    """Mean and standard deviation of each sensor over the cycle, in the order of data.extract_features."""
    return np.array([v for s in sensors for v in (raw[s].mean(), raw[s].std())])


# -------------------------------------------------------------------------------------------------- text
def render_proposal(p: Proposal, model: RecoveryModel) -> str:
    r = p.result
    L = []
    a = L.append
    a(f"LIVE RECOVERY  held-out test cycle {p.cycle} (dataset cycle {p.dataset_cycle})   model {r.model_id}: {model.meta['split']} split, seed {model.meta['seed']}, "
      f"{model.A.shape[1]} stored patterns, ridge lambda {model.lam:g}")
    a("=" * 110)
    a("1. The measured cycle and the SIMULATED outage")
    a(f"   Sensor(s) {', '.join(p.sensors)} declared MISSING: {', '.join(model.names[i] for i in p.missing_features)} are withheld (the recovery function receives NaN there).")
    a(f"   {len(model.sensors) - len(p.sensors)} sensors ({model.p - len(p.missing_features)} features) are observed. Observed readings furthest from the training mean:")
    for name, v, unit, z in p.unusual:
        a(f"      {name:10s} {v:12.4f} {unit:5s}  ({z:+.2f} training standard deviations)")
    a("")
    a("2. PROPOSAL (computed from the observed readings only; nothing hidden has been shown yet)")
    if r.estimates:
        for e in r.estimates:
            a(f"   {e.sensor}: estimated 60 s mean {e.mean:.4f} {e.unit}, standard deviation {e.std:.4f} {e.unit}")
    else:
        a("   no usable estimate")
    a(f"   gate score {'n/a' if r.score is None else format(r.score, '.3f')}   threshold (validation) {r.threshold:.3f}   -> {r.status}")
    a(f"   {r.status_text}")
    t = p.timing
    prep = f"{t['feature_prep_ms']:.3f} ms (60 s raw samples -> 28 features; stored-feature agreement {t['feature_prep_check']:.1e})" if t["feature_prep_ms"] is not None else "not measured (skipped, or raw files not found)"
    a(f"   latency: feature preparation {prep}; inference (ridge estimate + gate) first call {t['inference_first_ms']:.3f} ms, median of {t['inference_repeats']} calls {t['inference_median_ms']:.3f} ms")
    a("   This is a measured latency of a 60-second summary model, not real-time control; the result is a supervisory proposal.")
    return "\n".join(L)


def render_reveal(p: Proposal, rv: Reveal, model: RecoveryModel) -> str:
    r = p.result
    h = list(p.missing_features)
    L = []
    a = L.append
    a("3. REVEAL: what was withheld")
    for s in p.sensors:
        im, isd = model.names.index(f"{s}_mean"), model.names.index(f"{s}_std")
        unit = UNITS.get(s, "")
        est = next((e for e in r.estimates if e.sensor == s), None)
        line = f"   {s}: measured mean {rv.truth[im]:.4f} {unit}, std {rv.truth[isd]:.4f} {unit}"
        if est is not None:
            line += f"   | estimate mean {est.mean:.4f} (error {est.mean - rv.truth[im]:+.4f}), std {est.std:.4f} (error {est.std - rv.truth[isd]:+.4f})"
        a(line)
    a(f"   hidden-feature RMSE of the proposal, standardized units: {rv.rmse_ridge:.3f}   (the project's 'bad case' line is 1.0)   decision was {r.status}")
    a(f"   condition label of this cycle (never used by the recovery): {rv.condition}")
    a("")
    a("4. The SAME cue through the Chapter 2 memories (explanation of the mechanism, not competing workflows)")
    for key, label in METHOD_LABELS:
        _, est, rmse = next(row for row in rv.rows if row[0] == key)
        a(f"   {label:38s} estimate ({', '.join(f'{model.names[i]} {v:.3f}' for i, v in zip(h, est))})   hidden-feature RMSE {rmse:.2f}")
    a("")
    a("5. What this does and does not show")
    a("   One illustrative held-out case, not evidence. An ACCEPT means only 'the observed readings resemble a stored pattern': accepted ridge cases still have occasional large errors.")
    a("   A FLAG does not repair the estimate. The outage is simulated on measured data; the supervisory system that would use the label is a proposal, not a tested controller.")
    return "\n".join(L)


def run_case(session: LiveSession, name: str, cycle: int, sensors, pause: bool, raw_dir: Path | None, out=print) -> str:
    p = session.propose(cycle, sensors, raw_dir)
    first = render_proposal(p, session.model)
    out(first)
    if pause:
        try:
            input("\n   [Enter] to REVEAL the withheld measurements ... ")
        except EOFError:
            pass
    out("")
    second = render_reveal(p, session.reveal(p), session.model)
    out(second)
    return first + "\n\n" + second


def interactive(session: LiveSession, raw_dir: Path | None) -> None:
    n = len(session.heldout)
    print(f"Choose a held-out test cycle (0..{n - 1}) and one or two missing sensors from {', '.join(session.model.sensors)}. Empty cycle = quit; presets: " +
          ", ".join(f"{k} (cycle {c}, {'+'.join(s)})" for k, (c, s) in PRESETS.items()))
    while True:
        raw = input("\ncycle or preset> ").strip()
        if not raw:
            return
        if raw in PRESETS:
            cycle, sensors = PRESETS[raw]
        else:
            try:
                cycle = int(raw)
                sensors = input("missing sensor(s), e.g. TS3 or 'FS1 TS2'> ").split()
            except ValueError:
                print("not a cycle number")
                continue
        try:
            run_case(session, raw, cycle, sensors, True, raw_dir)
        except ValueError as e:
            print(f"cannot run: {e}")


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cycle", type=int, help="held-out test cycle index (0-based within the test partition)")
    ap.add_argument("--sensors", nargs="+", help="one or two missing sensors, e.g. TS3 or FS1 TS2")
    ap.add_argument("--preset", choices=list(PRESETS), help="a prepared example")
    ap.add_argument("--pause", action="store_true", help="wait for Enter before the reveal")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--save", action="store_true", help="write results/live_demo_transcript_<name>.txt")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the bundle from data/processed/features.npz")
    ap.add_argument("--no-raw", action="store_true", help="skip the raw-sample feature-preparation timing")
    a = ap.parse_args(argv)
    if a.rebuild or not BUNDLE.exists():
        if not FEATURES.exists():
            print(f"neither {BUNDLE.name} nor {FEATURES} exists: run src/prepare.py first (see README)", file=sys.stderr)
            return 2
        print(f"building {BUNDLE} ...", flush=True)
        build_bundle()
    model, store = load_bundle()
    session = LiveSession(model, store)
    raw_dir = None if a.no_raw else RAW_DIR
    if a.interactive:
        interactive(session, raw_dir)
        return 0
    if (a.cycle is None) != (a.sensors is None):
        ap.error("--cycle and --sensors go together")
    cases = {"custom": (a.cycle, a.sensors)} if a.cycle is not None else {a.preset: PRESETS[a.preset]} if a.preset else PRESETS
    for name, (cycle, sensors) in cases.items():
        name = name if name != "custom" else f"cycle{cycle}_{'+'.join(sensors)}"
        try:
            text = run_case(session, name, cycle, sensors, a.pause, raw_dir)
        except ValueError as e:
            print(f"cannot run: {e}", file=sys.stderr)
            return 2
        print()
        if a.save:
            (ROOT / "results" / f"live_demo_transcript_{name}.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
