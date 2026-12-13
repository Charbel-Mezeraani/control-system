"""Nonlinear plant: Duffing oscillator  m x'' + c x' + k x + k3 x^3 = u  (RK4)."""
import numpy as np


class DuffingPlant:
    def __init__(self, m=1.0, c=0.4, k=2.0, k3=1.5, dt=0.05, u_max=10.0,
                 noise_std=0.0, seed=0):
        self.m, self.c, self.k, self.k3 = m, c, k, k3
        self.dt, self.u_max, self.noise_std = dt, u_max, noise_std
        self.rng = np.random.default_rng(seed)
        self.s = np.zeros(2)  # [position, velocity]

    def reset(self, x0=0.0, v0=0.0):
        self.s = np.array([x0, v0], dtype=float)
        return self.measure()

    def _f(self, s, u):
        x, v = s
        return np.array([v, (u - self.c * v - self.k * x - self.k3 * x**3) / self.m])

    def step(self, u):
        u = float(np.clip(u, -self.u_max, self.u_max))
        h, s = self.dt, self.s
        k1 = self._f(s, u)
        k2 = self._f(s + h / 2 * k1, u)
        k3 = self._f(s + h / 2 * k2, u)
        k4 = self._f(s + h * k3, u)
        self.s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.measure()

    def measure(self):
        return self.s[0] + self.noise_std * self.rng.standard_normal()
