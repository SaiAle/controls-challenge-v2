from . import BaseController
import numpy as np


class Controller(BaseController):
  """Baseline PID with anti-windup. No feed-forward, no low-pass, no v-scaling.

  Identical gains to the reference pid.py (p=0.195, i=0.100, d=-0.053) but
  adds integral anti-windup: the integral accumulator freezes when the raw
  output exceeds the saturation threshold.
  """
  def __init__(self):
    self.p = 0.195
    self.i = 0.100
    self.d = -0.053
    self.aw_threshold = 1.9
    self.error_integral = 0.0
    self.prev_error = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = (target_lataccel - current_lataccel)
    d_error = error - self.prev_error
    self.prev_error = error

    raw = self.p * error + self.i * self.error_integral + self.d * d_error

    if abs(raw) < self.aw_threshold:
      self.error_integral += error

    return float(np.clip(raw, -2.0, 2.0))