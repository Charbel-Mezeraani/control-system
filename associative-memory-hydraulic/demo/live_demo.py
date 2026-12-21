"""Live demo: compute a recovery proposal for a held-out measured cycle with a simulated sensor outage, THEN reveal what was hidden. Runs offline.

    python demo/live_demo.py                              # both prepared examples: TS3 (accepted) and PS4 (flagged failure)
    python demo/live_demo.py --pause                      # stop before the reveal; press Enter to reveal
    python demo/live_demo.py --cycle 100 --sensors FS1 TS2    # any held-out test cycle, one or two missing sensors
    python demo/live_demo.py --interactive                # choose cycle and sensors during the talk
    python demo/live_demo.py --save                       # also write results/live_demo_transcript_<name>.txt (the offline fallback)
    python demo/live_demo.py --rebuild                    # rebuild results/live_demo_bundle.npz from data/processed/features.npz

The model is the prepared bundle results/live_demo_bundle.npz (seed 0, ordinary split): scaler and stored patterns from TRAINING cycles, ridge lambda and the gate threshold from
VALIDATION cycles, plus the TEST cycles' 28 physical-unit features. recover() receives only the cue (the missing features are NaN) and the mask; LiveSession.propose then gives the SAME cue to learned_estimate(), so BEFORE the reveal the screen shows two proposals: the ridge (live, with the ACCEPT / FLAG decision) and the validation-selected trained neural memory (a tested candidate with no decision; an invalid estimate is labelled INVALID, never hidden or clamped). If data/raw/extracted exists, the cue's
observed features are computed from the raw 60 s samples of the OBSERVED sensors only (the hidden sensor's raw file is not opened); otherwise the saved features are used with the hidden
ones withheld (--no-raw forces that path). The hidden measured values, saved or raw, are read only inside reveal(), after the proposal has been computed and printed.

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

from recovery import DEFAULT_POLICY, UNITS, LearnedEstimate, RecoveryModel, RecoveryResult, chapter2_comparison, cycle_cue, learned_estimate, recover  # noqa: E402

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
    model = RecoveryModel.from_setup(S, learned=True)           # also trains and stores the validation-selected observed -> hidden readouts (a tested comparison; recover() does not use them)
    te = S.idx["test"]
    np.savez_compressed(path, names=np.array(model.names), sensors=np.array(model.sensors), mean=model.mean, std=model.std, A=model.A, P=model.P, lam=model.lam, tau=model.tau,
                        meta=np.array(json.dumps(model.meta)), heldout_X=feats["X"][te], heldout_ids=te, heldout_profile=feats["profile"][te], **model.learned_arrays())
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
    source: str = "saved features (hidden features withheld)"     # where the observed features of the cue came from
    raw_dir: Path | None = None                      # set only when the cue was computed from raw samples of the OBSERVED sensors
    learned: LearnedEstimate | None = None           # TESTED CANDIDATE, computed BEFORE the reveal from the same masked cue as `result`: the validation-selected trained readout (None: one missing sensor only, or the model has none). No decision.


@dataclass(frozen=True)
class Reveal:
    truth: np.ndarray
    rmse_ridge: float                                # standardized hidden-feature RMSE of the proposal
    rows: tuple                                      # (method key, estimate in physical units for each missing feature, standardized hidden-feature RMSE)
    condition: dict
    raw_check: float | None = None                   # raw-enabled runs only: max |features recomputed from the hidden sensor's raw samples - saved measured features|, computed AFTER the proposal
    learned: LearnedEstimate | None = None           # the same object the proposal carried (the candidate's estimate was fixed before the reveal)
    learned_rmse: float | None = None                # its standardized hidden-feature RMSE, computed only now


class LiveSession:
    def __init__(self, model: RecoveryModel, store: dict):
        self.model, self.events = model, []
        self.heldout = HeldOut(store, self.events)
        self._issued: set = set()

    def propose(self, cycle: int, sensors, raw_dir: Path | None = None, repeats: int = 100) -> Proposal:
        """Compute the proposal. With raw_dir (and the raw files present) the cue's observed features are computed from the raw samples of the OBSERVED sensors only; otherwise the saved
        features are used. Either way the hidden sensor's data (saved or raw) is not touched here."""
        if not 0 <= cycle < len(self.heldout):
            raise ValueError(f"held-out cycle must be in 0..{len(self.heldout) - 1}, got {cycle}")
        names, h = self.model.missing_features(sensors)
        cue = self.heldout.cue(cycle, h)                                         # saved features with the missing ones withheld (NaN)
        timing, source, used_raw = {"raw_note": None}, "saved features (hidden features withheld)", None
        if raw_dir is not None and Path(raw_dir).is_dir():
            observed = [s for s in self.model.sensors if s not in names]
            try:
                t0 = time.perf_counter()
                raw = self._read_raw(Path(raw_dir), observed, int(self.heldout.ids[cycle]))
                timing["raw_read_ms"] = (time.perf_counter() - t0) * 1e3
                raw_cue = cue_from_raw(raw, self.model.names)
                timing["feature_prep_first_ms"], timing["feature_prep_median_ms"] = _timeit(lambda: cue_from_raw(raw, self.model.names), min(repeats, 20))
                timing["feature_prep_check"] = float(np.nanmax(np.abs(raw_cue - cue)))             # observed features only: the hidden ones are NaN on both sides
                cue, used_raw = raw_cue, Path(raw_dir)
                source = f"computed from the raw 60 s samples of the {len(observed)} observed sensors"
            except (OSError, ValueError, StopIteration) as e:
                timing["raw_note"] = f"raw path failed ({type(e).__name__}); the saved features were used instead"
        timing["inference_first_ms"], timing["inference_median_ms"] = _timeit(lambda: recover(self.model, cue, list(names)), max(1, repeats))
        timing["inference_repeats"] = max(1, repeats)
        self.events.append(("propose", cycle))
        result = recover(self.model, cue, list(names))
        candidate = learned_estimate(self.model, cue, list(names))            # the SAME cue object recover() just received (hidden features NaN); no truth, saved or raw, is involved
        p = Proposal(cycle, int(self.heldout.ids[cycle]), names, tuple(int(i) for i in h), cue, result, self._unusual(cue), timing, source, used_raw, candidate)
        self._issued.add(id(p))
        return p

    def reveal(self, p: Proposal) -> Reveal:
        if id(p) not in self._issued:
            raise RuntimeError("reveal() needs a proposal from this session: compute and show the proposal first")
        self.events.append(("reveal", p.cycle))
        truth = self.heldout.truth(p.cycle)
        h = np.array(p.missing_features)
        m = self.model
        raw_check = None
        if p.raw_dir is not None:                                                # only now are the hidden sensors' raw files opened
            try:
                raw = self._read_raw(p.raw_dir, list(p.sensors), p.dataset_cycle)
                raw_check = float(np.max(np.abs(cue_from_raw(raw, m.names)[h] - truth[h])))
            except (OSError, ValueError, StopIteration):
                raw_check = float("nan")                                          # the cross-check failed; the saved measured values are still revealed
        zt = (truth[h] - m.mean[h]) / m.std[h]
        comp = chapter2_comparison(m, p.cue, list(p.sensors))
        rows = tuple((k, m.to_physical(h, comp[k]), float(np.sqrt(np.mean((comp[k] - zt) ** 2)))) for k, _ in METHOD_LABELS)
        rmse = float(np.sqrt(np.mean(((p.result.repaired[h] - truth[h]) / m.std[h]) ** 2))) if p.result.repaired is not None else float("nan")
        lrn = p.learned                                                         # computed in propose() from the cue; the truth is used below only to score it
        lrn_rmse = float(np.sqrt(np.mean(((lrn.repaired[h] - truth[h]) / m.std[h]) ** 2))) if lrn is not None else None
        return Reveal(truth, rmse, rows, self.heldout.condition(p.cycle), raw_check, lrn, lrn_rmse)

    def _read_raw(self, raw_dir: Path, sensors, row: int) -> dict:
        for s in sensors:
            self.events.append(("raw_read", s))
        return read_raw_cycle(raw_dir, sensors, row)

    def _unusual(self, cue: np.ndarray, n: int = 4) -> tuple:
        m = self.model
        obs = np.flatnonzero(np.isfinite(cue))
        z = (cue[obs] - m.mean[obs]) / m.std[obs]
        top = obs[np.argsort(-np.abs(z))[:n]]
        return tuple((m.names[i], float(cue[i]), UNITS.get(m.names[i].rsplit("_", 1)[0], ""), float((cue[i] - m.mean[i]) / m.std[i])) for i in top)


def read_raw_cycle(raw_dir: Path, sensors, row: int) -> dict:
    """The 60 s raw samples of the GIVEN sensors for ONE cycle (one line per sensor file). Only the files of the sensors asked for are opened."""
    out = {}
    for s in sensors:
        with open(raw_dir / f"{s}.txt", encoding="utf-8") as f:
            out[s] = np.array(next(islice(f, row, row + 1)).split(), dtype=float)
    return out


def cue_from_raw(raw: dict, feature_names) -> np.ndarray:
    """Mean and standard deviation over the cycle (as data.extract_features) of every sensor present in `raw`; NaN for the features of sensors that are not in `raw`."""
    cue = np.full(len(feature_names), np.nan)
    for i, n in enumerate(feature_names):
        sensor, kind = n.rsplit("_", 1)
        if sensor in raw:
            cue[i] = raw[sensor].mean() if kind == "mean" else raw[sensor].std()
    return cue


def _timeit(fn, repeats: int) -> tuple[float, float]:
    """(first call, median over `repeats` calls) in milliseconds."""
    runs = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - t0) * 1e3)
    return runs[0], float(np.median(runs))


# -------------------------------------------------------------------------------------------------- text
def candidate_validity(L_: LearnedEstimate | None) -> str:
    """The trained candidate has no ACCEPT / FLAG, but an invalid estimate is still labelled invalid: shown as computed, never hidden and never clamped."""
    if L_ is None:
        return "not available"
    bad = [t for ok, t in ((L_.finite, "non-finite estimate"), (L_.std_nonnegative, "negative standard deviation")) if not ok]
    return "INVALID: " + " and ".join(bad) + " (shown as computed, not clamped)" if bad else "valid: finite, standard deviation >= 0"


def render_proposal(p: Proposal, model: RecoveryModel) -> str:
    r = p.result
    L = []
    a = L.append
    a(f"LIVE RECOVERY  held-out test cycle {p.cycle} (dataset cycle {p.dataset_cycle})   model {r.model_id}: {model.meta['split']} split, seed {model.meta['seed']}, "
      f"{model.A.shape[1]} stored patterns, ridge lambda {model.lam:g}   decision policy {r.policy}" + (f"   trained readout {model.learned_id}" if model.learned else ""))
    a("=" * 110)
    a("1. The measured cycle and the SIMULATED outage")
    a(f"   Sensor(s) {', '.join(p.sensors)} declared MISSING: {', '.join(model.names[i] for i in p.missing_features)} are withheld (the recovery function receives NaN there).")
    a(f"   {len(model.sensors) - len(p.sensors)} sensors ({model.p - len(p.missing_features)} features) are observed. Observed readings furthest from the training mean:")
    for name, v, unit, z in p.unusual:
        a(f"      {name:10s} {v:12.4f} {unit:5s}  ({z:+.2f} training standard deviations)")
    a("")
    a("2. PROPOSALS (both computed from the SAME observed cue; nothing hidden has been shown yet)")
    a("   RIDGE - the live proposal (this one carries the ACCEPT / FLAG decision):")
    if r.estimates:
        for e in r.estimates:
            a(f"   {e.sensor}: estimated 60 s mean {e.mean:.4f} {e.unit}, standard deviation {e.std:.4f} {e.unit}")
    else:
        a("   no usable estimate")
    a(f"   gate score {'n/a' if r.score is None else format(r.score, '.3f')}   threshold (validation) {r.threshold:.3f}   -> {r.status}")
    a(f"   {r.status_text}")
    a("   TRAINED NEURAL MEMORY - a tested candidate with NO ACCEPT / FLAG decision (no gate, no validity policy of its own; the decision above is the ridge's):")
    L_ = p.learned
    if L_ is None:
        a("      not available here (the trained readouts exist for one missing sensor only, or this model carries none)")
    else:
        a(f"      {L_.sensor}: estimated 60 s mean {L_.mean:.4f} {L_.unit}, standard deviation {L_.std:.4f} {L_.unit}   [{candidate_validity(L_)}]")
        a(f"      Chapter 2 error-correction rule, weights learned from the stored TRAIN patterns, learning rate {L_.eta:g} and stopping epoch {L_.epochs} chosen on validation cycles (identity {L_.learned_id}); not refitted here.")
    t = p.timing
    a(f"   cue source: {p.source}")
    if p.raw_dir is not None:
        a(f"   feature preparation (mean and std of those sensors' raw samples, already in memory; disk reading EXCLUDED): first call {t['feature_prep_first_ms']:.3f} ms, median {t['feature_prep_median_ms']:.3f} ms")
        a(f"      (reading the raw files from disk took {t['raw_read_ms']:.1f} ms and is not counted; the cue agrees with the saved observed features to {t['feature_prep_check']:.1e})")
    else:
        a("   feature preparation: not timed (the saved features were used; the raw-sample path was off or unavailable)" + (f"; {t['raw_note']}" if t.get("raw_note") else ""))
    a(f"   inference = recover() on the cue (validation, standardization, ridge solve, gate score; raw reading and feature preparation EXCLUDED): first call {t['inference_first_ms']:.3f} ms, "
      f"median of {t['inference_repeats']} calls {t['inference_median_ms']:.3f} ms")
    a("   These are measured latencies of a 60-second summary model on this machine, not real-time control; the result is a supervisory proposal.")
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
            line += f"   | ridge estimate mean {est.mean:.4f} (error {est.mean - rv.truth[im]:+.4f}), std {est.std:.4f} (error {est.std - rv.truth[isd]:+.4f})"
        a(line)
    a(f"   ridge (live proposal): hidden-feature RMSE, standardized units: {rv.rmse_ridge:.3f}   (the project's 'bad case' line is 1.0)   decision was {r.status}")
    L_ = rv.learned
    if L_ is None:
        a("   trained neural memory (tested candidate): not available here")
    else:
        im, isd = model.names.index(f"{L_.sensor}_mean"), model.names.index(f"{L_.sensor}_std")
        a(f"   {L_.sensor} trained neural memory (tested candidate, no decision): estimate mean {L_.mean:.4f} (error {L_.mean - rv.truth[im]:+.4f}), std {L_.std:.4f} (error {L_.std - rv.truth[isd]:+.4f})   "
          f"hidden-feature RMSE {rv.learned_rmse:.3f}   [{candidate_validity(L_)}]")
    if rv.raw_check is not None:
        a(f"   the hidden sensor's raw samples were opened only now; " + (f"their mean and std agree with the saved measured values to {rv.raw_check:.1e}" if np.isfinite(rv.raw_check) else "they could not be read, so the saved measured values are shown without that cross-check"))
    a(f"   condition label of this cycle (never used by the recovery): {rv.condition}")
    a("")
    a("4. The SAME cue through the Chapter 2 memories (explanation of the mechanism, not competing workflows)")
    for key, label in METHOD_LABELS:
        _, est, rmse = next(row for row in rv.rows if row[0] == key)
        a(f"   {label:38s} estimate ({', '.join(f'{model.names[i]} {v:.3f}' for i, v in zip(h, est))})   hidden-feature RMSE {rmse:.2f}")
    a("")
    a("5. TESTED COMPARISON, not the live decision: the trained observed -> hidden memory (its estimate was fixed in section 2, from the same cue and mask; the reveal only scores it)")
    if L_ is None:
        a("   not available here (the trained readouts exist for one missing sensor only, or this model carries none)")
    else:
        a(f"   hidden-feature RMSE: trained neural memory {rv.learned_rmse:.3f} against ridge {rv.rmse_ridge:.3f} on this one case. A 2 x 26 readout W learned from the stored TRAIN patterns (observed -> hidden rows) with the Chapter 2")
        a(f"   error-correction rule, learning rate {L_.eta:g}, stopping epoch {L_.epochs} chosen on validation cycles, stored in the model (identity {L_.learned_id}), not refitted here. It has no gate and no validity policy: the {r.status} above is the")
        a(f"   ridge's decision. Validity of its estimate: {candidate_validity(L_)}. Exploratory: the test cohorts of the five-seed comparison were reused; one case proves nothing.")
    a("")
    a("6. What this does and does not show")
    a("   One illustrative held-out case, not evidence. An ACCEPT means only 'the observed readings resemble a stored pattern' and the estimate passed the validity checks of the decision policy shown above")
    a("   (finite, std >= 0 and, post hoc, a pressure mean not below -1.01325 bar). That floor is an ASSUMPTION (a gauge sensor at standard atmosphere; the dataset does not say whether PS4 is gauge or absolute),")
    a("   not a guaranteed limit: accepted ridge cases still have occasional large errors, and pressure estimates between -1.013 bar and 0 are not excluded.")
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


REPLAY_CYCLES = tuple(range(0, 400, 50))          # fixed BEFORE running: every 50th held-out cycle; the sensor of the i-th case is model.sensors[(5 i) mod 14]


def replay_rows(session: LiveSession, cycles=REPLAY_CYCLES) -> list[dict]:
    """The structured rows of the offline replay (the one place that runs propose -> decide -> reveal for it): the slide figure and the printed table both read these, so nothing is computed twice."""
    m, rows = session.model, []
    for i, cycle in enumerate(cycles):
        sensor = m.sensors[(5 * i) % len(m.sensors)]
        p = session.propose(cycle, [sensor], None, repeats=1)
        rv = session.reveal(p)
        r = p.result
        e = r.estimates[0] if r.estimates else None
        reasons = []
        for t in r.reasons:
            reasons.append("unfamiliar cue (gate)" if "gate score" in t else "assumed pressure floor" if "assumed-implausible" in t else "negative std" if "negative" in t else t[:30])
        reason = "gate and validity checks passed" if r.status == "ACCEPT" else ", ".join(reasons)
        rows.append({"cycle": cycle, "sensor": sensor, "estimate": e, "status": r.status, "reason": reason, "rmse": rv.rmse_ridge, "learned_rmse": rv.learned_rmse})
    return rows


def replay(session: LiveSession, out=print, cycles=REPLAY_CYCLES) -> str:
    """A short OFFLINE REPLAY of held-out 60-second cycles through the actual recover() path (the same propose -> decide -> reveal functions as the demo): the proposed value, ACCEPT or FLAG,
    the reason, and the error that is revealed afterwards. Cycles and sensors are fixed in advance, not chosen by their outcomes. This is not real-time and not closed-loop control."""
    m = session.model
    L = ["OFFLINE REPLAY of held-out 60 s cycles with SIMULATED outages (the actual recover() path; the measured value is revealed after each decision)",
         f"model {m.model_id}   decision policy {DEFAULT_POLICY}   cycles {', '.join(str(c) for c in cycles[:3])}, ... (every 50th in the saved replay); sensor of case i = sensors[(5 i) mod 14] (fixed in advance)",
         "=" * 116,
         f"{'cycle':>5} {'sensor':6} {'proposed mean':>16} {'decision':8} {'reason':36} {'revealed error (RMSE, std units)':>34}"]
    for w in replay_rows(session, cycles):
        e = w["estimate"]
        tested = f"   (tested trained memory {w['learned_rmse']:.2f})" if w["learned_rmse"] is not None else ""
        L.append(f"{w['cycle']:5d} {w['sensor']:6} {'-' if e is None else format(e.mean, '.3f') + ' ' + e.unit:>16} {w['status']:8} {w['reason']:36} {w['rmse']:>12.2f}{tested}")
    L.append("")
    L.append(f"This is an offline replay of measured 60-second cycles with simulated outages. It is not real-time, not closed-loop control and not evidence of accuracy: {'eight' if len(cycles) == 8 else len(cycles)} cases. The decision and the error")
    L.append("columns are the ridge's; the trained memory is shown only as a tested comparison.")
    text_ = "\n".join(L)
    out(text_)
    return text_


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
    ap.add_argument("--replay", action="store_true", help="offline replay of eight held-out cycles through the same recover() path (writes results/live_demo_replay.txt with --save)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the bundle from data/processed/features.npz")
    ap.add_argument("--no-raw", action="store_true", help="use the saved features instead of computing the cue from the raw samples of the observed sensors")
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
    if a.replay:
        text = replay(session)
        if a.save:
            (ROOT / "results" / "live_demo_replay.txt").write_text(text + "\n", encoding="utf-8")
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
