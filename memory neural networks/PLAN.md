# Project Plan: Memory Neural Networks for Control Systems

**Goal:** Show that neural networks with memory (LSTM/GRU) can identify and control a nonlinear dynamic plant better than memoryless networks, and compare against a classical PID baseline.

**Plant (assumed):** Duffing oscillator (nonlinear spring + damping, optional friction/noise): m·x'' + c·x' + k·x + k3·x³ = u.
Easy to swap later for a DC motor, inverted pendulum or cart-pole.

## Phases

| # | Phase | Deliverable | Status |
|---|-------|-------------|--------|
| 1 | Foundations: plant simulator, PID baseline, data generation | `src/plant.py`, `src/data.py`, baseline plot | started |
| 2 | System identification: feedforward NARX (no memory) vs LSTM/GRU | `src/identify.py`, one-step & multi-step RMSE | todo |
| 3 | Control: NN controller (inverse model / direct policy) and learned-model MPC | `src/control.py`, closed-loop step-response plots | todo |
| 4 | Robustness: noise, disturbances, parameter drift, unseen setpoints | robustness table & plots | todo |
| 5 | Evaluation: metrics (IAE, overshoot, settling time, control effort) for PID vs FFNN vs LSTM | results tables | todo |
| 6 | Report/presentation | final report, slides | todo |

## Phase details
1. **Foundations** – RK4 simulator, PID tuned on the plant, random multi-sine/PRBS excitation data (train/val/test split).
2. **Identification** – Input: window of past (y, u); output: next y. Compare window length, hidden size, multi-step rollout error (drift).
3. **Control** – (a) inverse-dynamics NN, (b) LSTM policy trained on the learned model via backprop-through-time, (c) sampling MPC on the learned model.
4. **Robustness** – Sensor noise, load disturbances, ±20% parameter changes.
5. **Evaluation** – Same scenarios for all controllers, multiple seeds.

## Stack
Python 3.11, NumPy, SciPy, Matplotlib, TensorFlow/Keras (installed).

## Milestones
- M1: baseline + dataset (this session)
- M2: LSTM beats NARX on multi-step prediction
- M3: closed-loop NN control working
- M4: full comparison + report
