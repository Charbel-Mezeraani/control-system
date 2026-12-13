"""Phase 1: PID baseline step response on the Duffing plant."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plant import DuffingPlant
from pid import PID


def run(ref_fn, T=20.0, kp=6.0, ki=4.0, kd=3.0):
    p = DuffingPlant(); ctl = PID(kp, ki, kd, p.dt)
    y = p.reset(); ts, ys, us, rs = [], [], [], []
    for k in range(int(T / p.dt)):
        r = ref_fn(k * p.dt); u = ctl(r, y); y = p.step(u)
        ts.append(k * p.dt); ys.append(y); us.append(u); rs.append(r)
    return map(np.array, (ts, ys, us, rs))


if __name__ == "__main__":
    t, y, u, r = run(lambda t: 1.0 if t < 10 else -0.5)
    iae = np.sum(np.abs(r - y)) * 0.05
    print(f"PID baseline IAE = {iae:.3f}")
    fig, ax = plt.subplots(2, 1, sharex=True)
    ax[0].plot(t, r, "--", label="ref"); ax[0].plot(t, y, label="PID"); ax[0].legend(); ax[0].set_ylabel("y")
    ax[1].plot(t, u); ax[1].set_ylabel("u"); ax[1].set_xlabel("t [s]")
    fig.savefig("../results/pid_baseline.png", dpi=120)
