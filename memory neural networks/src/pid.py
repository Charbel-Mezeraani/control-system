import numpy as np


class PID:
    def __init__(self, kp, ki, kd, dt, u_max=10.0, tau_d=0.1):
        self.kp, self.ki, self.kd, self.dt, self.u_max, self.tau_d = kp, ki, kd, dt, u_max, tau_d
        self.reset()

    def reset(self):
        self.i, self.prev_e, self.d = 0.0, 0.0, 0.0

    def __call__(self, ref, y):
        e = ref - y
        a = self.dt / (self.tau_d + self.dt)
        self.d += a * ((e - self.prev_e) / self.dt - self.d)  # filtered derivative
        u_unsat = self.kp * e + self.ki * self.i + self.kd * self.d
        u = np.clip(u_unsat, -self.u_max, self.u_max)
        if u == u_unsat:  # anti-windup
            self.i += e * self.dt
        self.prev_e = e
        return u
