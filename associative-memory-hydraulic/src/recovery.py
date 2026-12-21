"""Runtime sensor-recovery API: ONE function that takes a measured cycle with a KNOWN missing sensor and returns a supervisory proposal.

    model  = RecoveryModel.from_setup(Setup(...))        # fitted on TRAINING cycles; lambda and the gate threshold chosen on VALIDATION cycles only
    result = recover(model, x_physical, missing=["PS4"])  # x_physical: 28 features in physical units; the missing features may hold anything (NaN is fine) and are never read

What it does (and does not do)
  * The estimator is the project's mask-aware ridge memory (src/memory.py::masked_ridge_recall, OUR extension). In standardized coordinates, with observed indices O and missing indices H,
        c = (A[O]^T A[O] + lambda I)^-1 A[O]^T z[O],   estimate = (A c)[H],   repaired[O] = input[O],   repaired[H] = estimate (converted back to physical units).
    masked_ridge_recall returns the FULL reconstruction A c (it also rewrites observed coordinates); that stays the benchmark's mathematics. Here observed readings are copied through.
  * The gate is the existing one (src/selective.py): RMS distance over the OBSERVED standardized coordinates between the cue and its nearest stored pattern; ACCEPT when the score is
    at most the validation-derived threshold. It judges the ridge estimate only; it is not a safety guarantee (see results/gate_summary.csv for what it misses).
  * The missing sensor is an INPUT (a simulated outage on measured data). This module does not detect which sensor failed, and nothing here is a tested controller.
  * The estimates are for the mean and standard deviation over a whole 60 s cycle, not a reconstructed waveform.

Bad input
  * Programming errors raise RecoveryInputError (a ValueError): wrong shape, unknown sensor name (the virtual sensors CE, CP, SE are not modelled), duplicate names, an empty mask.
  * Data conditions return a FLAG with reasons and never an accidental ACCEPT or a NaN score: no observed sensor left, a non-finite observed reading, more missing sensors than the
    1-2 the gate was validated on, a non-finite estimate, an impossible negative standard deviation, and, under decision policy v2 only, an estimated pressure mean below
    PRESSURE_FLOOR_BAR (an ASSUMPTION-based, post-hoc, exploratory screen; all reported as computed, never clamped). Other means, and pressure means between the floor and 0, are NOT range-checked.

Tested comparison (not part of recover()): a model built with learned=True also carries the trained observed-to-hidden readouts of src/masked_learning.py, one per one-sensor mask, learned from the stored
TRAIN-derived keys with the Chapter 2 error-correction rule; the learning rate and the stopping epoch were chosen on VALIDATION cycles when the bundle was built, and the weights are stored, never refitted
at run time. learned_estimate() applies them to the same cue and mask. It has no gate and no validity policy of its own: the ACCEPT/FLAG decision in recover() applies to the ridge estimate only.

Traceability: model_id identifies only the stored model parameters (scaler, patterns, lambda, threshold). The DECISION POLICY is named separately in RecoveryResult.policy:
  validity-v1                          gate + finite/std/missing-count checks (the runtime as first built)
  validity-v2+assumed-pressure-floor   v1 + the assumed pressure floor (the default). The same fitted memory and threshold can therefore give different decisions under v1 and v2,
                                       and the result says which policy decided.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from data import feature_indices
from memory import correlation_memory, error_correction_memory, pseudo_inverse_memory
from masked_learning import learned_identity, readout_weights, fit_choice
from selective import calibrate_threshold, nearest_score

UNITS = {**{f"PS{i}": "bar" for i in range(1, 7)}, "EPS1": "W", "FS1": "l/min", "FS2": "l/min", **{f"TS{i}": "°C" for i in range(1, 5)}, "VS1": "mm/s"}
MAX_VALIDATED_MISSING = 2          # the gate threshold, lambda and every reported result refer to one or two missing sensors
# POST-HOC, ASSUMPTION-BASED, EXPLORATORY (noticed by examining test outcomes; see TECHNICAL_DEFENSE_GUIDE.md). The floor assumes that a pressure in bar is a GAUGE reading referenced to STANDARD
# atmosphere (1.01325 bar): a perfect vacuum would then read -1.01325 bar. This is NOT a guaranteed physical limit: (a) the dataset documentation says only "Pressure, bar" and does not say whether
# PS4 is gauge or absolute; (b) a gauge sensor references the LOCAL ambient pressure, which varies by a few percent; (c) if the sensor is absolute, the true floor is 0 and values between this floor
# and 0 are impossible but are NOT flagged; (d) the documentation gives no range and no explanation of PS4's exact zeros. The rule only flags estimates that would need a vacuum deeper than the
# assumed ambient atmosphere, it never clamps, and it applies to sensors in bar (PS1-PS6) only.
PRESSURE_FLOOR_BAR = -1.01325
RANGE_REASON = "assumed-implausible mean"
POLICY_V1 = "validity-v1"
POLICY_V2 = "validity-v2+assumed-pressure-floor"
POLICIES = (POLICY_V1, POLICY_V2)
DEFAULT_POLICY = POLICY_V2
GATE_NOTE = "applies to the mask-aware ridge estimate only"


class RecoveryInputError(ValueError):
    """The call itself is malformed (shape, sensor names, empty or duplicate mask)."""


@dataclass(frozen=True)
class SensorEstimate:
    sensor: str
    unit: str
    mean: float                    # estimate of the sensor's 60 s mean, physical units
    std: float                     # estimate of the sensor's 60 s standard deviation, physical units (may be negative = invalid; never clamped)


@dataclass(frozen=True)
class RecoveryResult:
    status: str                                    # "ACCEPT" or "FLAG"
    reasons: tuple                                 # why FLAG (empty when ACCEPT)
    score: float | None                            # gate score over the observed standardized coordinates (None if it cannot be computed)
    threshold: float                               # validation-derived threshold
    missing_sensors: tuple
    missing_features: tuple                        # feature indices of the missing sensors' mean and std
    estimates: tuple                               # SensorEstimate per missing sensor ((): no usable estimate)
    repaired: np.ndarray | None                    # 28 physical values: observed copied through unchanged, missing = estimate. For analysis unless accepted_replacement.
    accepted_replacement: bool                     # True only for ACCEPT
    gate_scope: str = GATE_NOTE
    model_id: str = ""                                # identifies the stored model parameters only (scaler, patterns, lambda, threshold)
    config: dict = field(default_factory=dict)
    policy: str = ""                                   # the decision policy that produced status and reasons (POLICIES); independent of model_id

    @property
    def status_text(self) -> str:
        if self.status == "ACCEPT":
            return f"ACCEPT: gate score {self.score:.3f} <= threshold {self.threshold:.3f}; the ridge estimate may be offered as the replacement ({self.gate_scope})"
        return f"FLAG: {'; '.join(self.reasons)}; the ridge estimate is shown for analysis only, NOT as an accepted replacement ({self.gate_scope})"


@dataclass
class RecoveryModel:
    """Everything the runtime needs, all fitted on training cycles (scaler, stored keys) or validation cycles (lambda, threshold)."""
    names: list
    sensors: list
    mean: np.ndarray
    std: np.ndarray
    A: np.ndarray                  # p x q unit-length stored keys
    P: np.ndarray                  # p x q pre-normalization stored patterns (the gate compares to these, as selective.py does)
    lam: float
    tau: float
    meta: dict
    _mem: dict = field(default_factory=dict, repr=False)
    learned: dict | None = None    # optional tested comparison: {'eta', 'epochs', 'sensors', 'W' (n_sensors x 2 x 26), 'selected_on', 'val_rmse'}; never used by recover()

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_setup(cls, S, accept_fraction: float | None = None, learned: bool = False) -> "RecoveryModel":
        """Take an evaluate.Setup (training-fitted scaler and keys). lambda is tuned on validation cycles if not yet done; the threshold is the validation quantile of selective.py."""
        if S.lam is None:
            S.tune_lambda()
        frac = S.cfg["gate"]["target_accept_fraction"] if accept_fraction is None else accept_fraction
        tau = calibrate_threshold(S, frac)
        meta = {"seed": int(S.seed), "split": S.split, "keys": S.keys, "k_per_state": int(S.cfg["k_per_state"]), "eta": float(S.cfg["eta"]),
                "max_epochs": int(S.cfg["max_epochs"]), "tol": float(S.cfg["tol"]), "accept_fraction": float(frac), "max_validated_missing": MAX_VALIDATED_MISSING,
                "counts": {k: int(len(v)) for k, v in S.idx.items()}}
        model = cls(names=list(S.names), sensors=list(S.sensors), mean=S.scaler.mean_.copy(), std=S.scaler.std_.copy(), A=S.A.copy(), P=S.P.copy(), lam=float(S.lam), tau=float(tau), meta=meta)
        if learned:                                           # slow (about half a minute): done once, when a bundle is built; the weights are then stored
            ch = fit_choice(S, S.cfg["eta_grid"])
            model.learned = {"eta": float(ch["eta"]), "epochs": int(ch["epochs"]), "sensors": list(S.sensors), "W": readout_weights(S, ch),
                             "selected_on": "validation cycles: one-sensor masks, noise 0 and 0.5, the cues the ridge lambda search also uses", "val_rmse": float(ch["val_rmse_lms"])}
        return model

    def learned_arrays(self) -> dict:
        """Arrays for np.savez: the trained readouts and their configuration (empty when the model has none)."""
        if self.learned is None:
            return {}
        cfg = {k: v for k, v in self.learned.items() if k != "W"}
        return {"learned_W": np.asarray(self.learned["W"], float), "learned_cfg": np.array(json.dumps(cfg))}

    @property
    def learned_id(self) -> str | None:
        """Identity of the trained readouts (stored keys, rule settings, weights); None when the model has none."""
        if self.learned is None:
            return None
        return learned_identity(self.A, self.learned["eta"], self.learned["epochs"], self.learned["W"])

    def save(self, path) -> None:
        np.savez_compressed(path, names=np.array(self.names), sensors=np.array(self.sensors), mean=self.mean, std=self.std, A=self.A, P=self.P, lam=self.lam, tau=self.tau,
                            meta=np.array(json.dumps(self.meta)), **self.learned_arrays())

    @classmethod
    def load(cls, path) -> "RecoveryModel":
        z = np.load(path, allow_pickle=False)
        return cls.from_arrays(z)

    @classmethod
    def from_arrays(cls, z) -> "RecoveryModel":
        learned = None
        if "learned_W" in z.files:
            learned = {**json.loads(str(z["learned_cfg"])), "W": np.array(z["learned_W"], float)}
        return cls(names=[str(n) for n in z["names"]], sensors=[str(s) for s in z["sensors"]], mean=np.array(z["mean"], float), std=np.array(z["std"], float), A=np.array(z["A"], float),
                   P=np.array(z["P"], float), lam=float(z["lam"]), tau=float(z["tau"]), meta=json.loads(str(z["meta"])), learned=learned)

    # ---------------------------------------------------------------- identity and units
    @property
    def p(self) -> int:
        return self.A.shape[0]

    @property
    def model_id(self) -> str:
        h = hashlib.sha256()
        for a in (self.mean, self.std, self.A, self.P, np.array([self.lam, self.tau])):
            h.update(np.ascontiguousarray(a, dtype=float).tobytes())
        h.update(json.dumps(self.names).encode())
        return h.hexdigest()[:12]

    def config(self) -> dict:
        return {"model_id": self.model_id, "estimator": "mask-aware ridge memory", "lambda": self.lam, "threshold": self.tau, "stored_patterns": int(self.A.shape[1]), **self.meta}

    def to_standardized(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.mean) / self.std

    def to_physical(self, idx, z) -> np.ndarray:
        """Standardized values of the features `idx` back to physical units (Standardizer.inverse, restricted to those features)."""
        return np.asarray(z, float) * self.std[idx] + self.mean[idx]

    def memories(self) -> dict:
        """The three Chapter 2 memories on the same stored keys (explanations only; built lazily, never used by recover())."""
        if not self._mem:
            self._mem = {"correlation": correlation_memory(self.A, self.A), "pseudo_inverse": pseudo_inverse_memory(self.A, self.A),
                         "error_correction": error_correction_memory(self.A, self.A, eta=self.meta["eta"], max_epochs=self.meta["max_epochs"], tol=self.meta["tol"])[0]}
        return self._mem

    # ---------------------------------------------------------------- mask handling
    def missing_features(self, missing) -> tuple[tuple, np.ndarray]:
        """Validate a mask of sensor names; return (sensor names in model order, sorted feature indices of their mean and std)."""
        if isinstance(missing, str):
            missing = [missing]
        try:
            names = list(missing)
        except TypeError:
            raise RecoveryInputError("`missing` must be a sensor name or a list of sensor names") from None
        if not names:
            raise RecoveryInputError("`missing` is empty: name at least one missing sensor")
        if not all(isinstance(n, str) for n in names):
            raise RecoveryInputError("`missing` must contain sensor names such as 'PS4'")
        if len(set(names)) != len(names):
            raise RecoveryInputError(f"duplicate sensor in the mask: {names}")
        unknown = [n for n in names if n not in self.sensors]
        if unknown:
            raise RecoveryInputError(f"unknown sensor(s) {unknown}; the modelled physical sensors are {self.sensors}")
        ordered = tuple(s for s in self.sensors if s in set(names))
        return ordered, feature_indices(self.names, ordered)


# -------------------------------------------------------------------------------------------------- the runtime function
def _flag(model: RecoveryModel, sensors, feats, reasons, score=None, estimates=(), repaired=None, policy: str = DEFAULT_POLICY) -> RecoveryResult:
    return RecoveryResult(status="FLAG", reasons=tuple(reasons), score=score, threshold=model.tau, missing_sensors=sensors, missing_features=tuple(int(i) for i in feats), estimates=tuple(estimates),
                          repaired=repaired, accepted_replacement=False, model_id=model.model_id, config=model.config(), policy=policy)


def recover(model: RecoveryModel, x, missing, policy: str = DEFAULT_POLICY) -> RecoveryResult:
    """Estimate the missing sensors of one cycle. `x`: 28 physical-unit features (mean and std of each of the 14 sensors, in model.names order); the entries of the missing sensors are
    never read. `missing`: a sensor name or list of names. `policy`: which decision policy to apply (POLICIES), a name and not data. Only the cue, the mask and that name reach this function: there is no
    parameter that could carry the hidden truth."""
    if policy not in POLICIES:
        raise RecoveryInputError(f"unknown decision policy {policy!r}; choose one of {POLICIES}")
    try:
        x = np.array(x, dtype=float)                                    # a private copy: the caller's array is never modified
    except (TypeError, ValueError):
        raise RecoveryInputError("`x` must be a numeric vector of 28 features") from None
    if x.shape != (model.p,):
        raise RecoveryInputError(f"`x` must have shape ({model.p},) = mean and std of the {len(model.sensors)} sensors, got {x.shape}")
    sensors, h = model.missing_features(missing)
    obs = np.setdiff1d(np.arange(model.p), h)
    if len(obs) == 0:
        return _flag(model, sensors, h, ["no observed sensor is left: nothing to recall from"], policy=policy)
    bad = [model.names[i] for i in obs if not np.isfinite(x[i])]
    if bad:
        return _flag(model, sensors, h, [f"non-finite observed reading(s): {', '.join(bad)}"], policy=policy)
    reasons = []
    if len(sensors) > model.meta.get("max_validated_missing", MAX_VALIDATED_MISSING):
        reasons.append(f"{len(sensors)} sensors missing: only 1-{MAX_VALIDATED_MISSING} were validated")

    z = np.zeros(model.p)
    z[obs] = (x[obs] - model.mean[obs]) / model.std[obs]                # standardized cue; the missing coordinates are never used
    Ao = model.A[obs]
    c = np.linalg.solve(Ao.T @ Ao + model.lam * np.eye(model.A.shape[1]), Ao.T @ z[obs])
    est_z = model.A[h] @ c
    score = float(nearest_score(model.P, z[:, None], obs)[0])           # observed coordinates only

    if not (np.isfinite(est_z).all() and np.isfinite(score)):
        return _flag(model, sensors, h, reasons + ["the estimate or the gate score is not finite"], score=score if np.isfinite(score) else None, policy=policy)
    est = model.to_physical(h, est_z)
    if not np.isfinite(est).all():                                       # finite in standardized units is not enough: the conversion to physical units can overflow
        return _flag(model, sensors, h, reasons + ["the estimate is not finite in physical units"], score=score, policy=policy)
    estimates = []
    for s in sensors:
        im, isd = model.names.index(f"{s}_mean"), model.names.index(f"{s}_std")
        estimates.append(SensorEstimate(s, UNITS.get(s, ""), float(est[list(h).index(im)]), float(est[list(h).index(isd)])))
        if estimates[-1].std < 0:
            reasons.append(f"{s}: estimated standard deviation {estimates[-1].std:.4g} {UNITS.get(s, '')} is impossible (negative)")
        if policy == POLICY_V2 and estimates[-1].unit == "bar" and estimates[-1].mean < PRESSURE_FLOOR_BAR:       # reported as computed, never clamped
            reasons.append(f"{s}: {RANGE_REASON}: estimated mean {estimates[-1].mean:.4g} bar is below the assumed floor {PRESSURE_FLOOR_BAR} bar "
                           f"(assumption: gauge sensor at standard atmosphere; PS4's reference is not documented)")
    repaired = x.copy()
    repaired[h] = est                                                    # observed coordinates keep exactly the input values
    if score > model.tau:
        reasons.append(f"gate score {score:.3f} is above the threshold {model.tau:.3f}: the observed readings are unlike every stored pattern")
    status = "FLAG" if reasons else "ACCEPT"
    return RecoveryResult(status=status, reasons=tuple(reasons), score=score, threshold=model.tau, missing_sensors=sensors, missing_features=tuple(int(i) for i in h), estimates=tuple(estimates),
                          repaired=repaired, accepted_replacement=status == "ACCEPT", model_id=model.model_id, config=model.config(), policy=policy)


def chapter2_comparison(model: RecoveryModel, x, missing) -> dict:
    """The SAME cue through the other methods, for explanation only (never part of recover()). Returns {method: standardized estimates of the missing features}, in feature order.
    The fixed-matrix memories receive 0 (the training mean) for the missing features exactly as evaluate.Setup.reconstruct does; the cue comes from the same x and mask."""
    x = np.array(x, dtype=float)
    sensors, h = model.missing_features(missing)
    obs = np.setdiff1d(np.arange(model.p), h)
    z = np.zeros(model.p)
    z[obs] = (x[obs] - model.mean[obs]) / model.std[obs]
    out = {"zero_fill": z[h]}
    d = ((z[obs][:, None] - model.P[obs]) ** 2).sum(axis=0)
    out["nearest_prototype"] = model.P[h, int(d.argmin())]
    for m, M in model.memories().items():
        out[m] = (M @ z)[h]
    c = np.linalg.solve(model.A[obs].T @ model.A[obs] + model.lam * np.eye(model.A.shape[1]), model.A[obs].T @ z[obs])
    out["masked_ridge"] = model.A[h] @ c
    return out


@dataclass(frozen=True)
class LearnedEstimate:
    """The trained observed-to-hidden readout applied to the SAME cue and mask as recover(). A tested comparison: it carries no decision."""
    sensor: str
    unit: str
    mean: float                     # estimate of the 60 s mean, physical units
    std: float                      # estimate of the 60 s standard deviation (may be negative = invalid; never clamped)
    finite: bool
    std_nonnegative: bool
    repaired: np.ndarray            # 28 physical values: observed copied through unchanged, missing = estimate
    learned_id: str
    eta: float
    epochs: int
    label: str = "tested comparison, not the live decision (the ACCEPT/FLAG decision applies to the ridge estimate only)"


def learned_estimate(model: RecoveryModel, x, missing) -> LearnedEstimate | None:
    """Apply the stored trained readout of ONE missing sensor to the cue `x` (28 physical features; the missing entries are never read). Same standardization as recover(). Returns None when the model
    has no trained readouts or when more than one sensor is missing (the readouts were trained for one-sensor masks). Nothing is refitted here, no hidden value is accepted, and the estimate is
    reported as computed: not clamped, not gated."""
    if model.learned is None:
        return None
    try:
        x = np.array(x, dtype=float)
    except (TypeError, ValueError):
        raise RecoveryInputError("`x` must be a numeric vector of 28 features") from None
    if x.shape != (model.p,):
        raise RecoveryInputError(f"`x` must have shape ({model.p},), got {x.shape}")
    sensors, h = model.missing_features(missing)
    if len(sensors) != 1:
        return None
    obs = np.setdiff1d(np.arange(model.p), h)
    if not np.all(np.isfinite(x[obs])):
        return None
    z = (x[obs] - model.mean[obs]) / model.std[obs]
    W = np.asarray(model.learned["W"], float)[model.learned["sensors"].index(sensors[0])]
    est_z = W @ z
    est = model.to_physical(h, est_z)
    im, isd = model.names.index(f"{sensors[0]}_mean"), model.names.index(f"{sensors[0]}_std")
    mean, std = float(est[list(h).index(im)]), float(est[list(h).index(isd)])
    repaired = x.copy()
    repaired[h] = est                                              # observed coordinates keep exactly the input values
    return LearnedEstimate(sensors[0], UNITS.get(sensors[0], ""), mean, std, bool(np.isfinite(est).all()), bool(std >= 0), repaired, model.learned_id, model.learned["eta"], model.learned["epochs"])


def cycle_cue(x_full, missing_features) -> np.ndarray:
    """A copy of a measured cycle with the missing features withheld (NaN): what a real outage would hand to recover()."""
    cue = np.array(x_full, dtype=float)
    cue[np.asarray(missing_features, dtype=int)] = np.nan
    return cue
