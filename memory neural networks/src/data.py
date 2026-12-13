"""Generate identification data with random multi-level + multi-sine excitation."""
import numpy as np
from plant import DuffingPlant


def excitation(n, dt, rng, u_max=6.0):
    t = np.arange(n) * dt
    hold = rng.integers(10, 60)
    levels = rng.uniform(-u_max, u_max, n // hold + 1)
    prbs = np.repeat(levels, hold)[:n]
    freqs = rng.uniform(0.05, 1.0, 3)
    sine = sum(rng.uniform(0.5, 2) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f in freqs)
    return np.clip(0.7 * prbs + 0.5 * sine, -u_max, u_max)


def generate(n_traj=60, n=400, noise_std=0.0, seed=0):
    rng = np.random.default_rng(seed)
    U, Y = [], []
    for i in range(n_traj):
        p = DuffingPlant(noise_std=noise_std, seed=seed * 1000 + i)
        y = [p.reset(rng.uniform(-1, 1), rng.uniform(-1, 1))]
        u = excitation(n, p.dt, rng)
        for k in range(n - 1):
            y.append(p.step(u[k]))
        U.append(u); Y.append(y)
    return np.array(U), np.array(Y)


if __name__ == "__main__":
    for name, seed in [("train", 0), ("val", 1), ("test", 2)]:
        U, Y = generate(seed=seed, n_traj=60 if name == "train" else 15)
        np.savez(f"../data/{name}.npz", u=U, y=Y)
        print(name, U.shape, Y.shape)
