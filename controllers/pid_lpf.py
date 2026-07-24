from . import BaseController
import numpy as np


class Controller(BaseController):
  """Baseline PID + steer low-pass filter only.

  Identical PID gains to pid.py. The only addition is a first-order
  low-pass on the steer output to reduce jerk without affecting
  steady-state tracking.
  """
  def __init__(self):
    self.p = 0.195
    self.i = 0.100
    self.d = -0.053
    self.alpha = 0.85
    self.error_integral = 0.0
    self.prev_error = 0.0
    self.prev_steer = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = (target_lataccel - current_lataccel)
    self.error_integral += error
    error_diff = error - self.prev_error
    self.prev_error = error

    raw = self.p * error + self.i * self.error_integral + self.d * error_diff
    steer = self.alpha * raw + (1.0 - self.alpha) * self.prev_steer
    steer = float(np.clip(steer, -2.0, 2.0))
    self.prev_steer = steer
    return steer