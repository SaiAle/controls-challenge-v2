from . import BaseController
import numpy as np


class Controller(BaseController):
  """PD + feed-forward controller. No integral term = no windup.

  Key insight from the leaderboard: baseline PID's D term is NEGATIVE (-0.053),
  acting as a lead compensator. Our design amplifies this with a stronger
  negative D and adds feed-forward on the target trajectory.
  """
  def __init__(self):
    self.p = 0.4
    self.d = -0.15
    self.kf_target = 0.15
    self.k_roll = 0.10
    self.alpha = 0.92
    self.prev_error = 0.0
    self.prev_steer = 0.0

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = (target_lataccel - current_lataccel)
    d_error = error - self.prev_error
    self.prev_error = error

    ff = self.kf_target * target_lataccel
    ff -= self.k_roll * state.roll_lataccel

    raw = self.p * error + self.d * d_error + ff

    steer = self.alpha * raw + (1.0 - self.alpha) * self.prev_steer
    steer = float(np.clip(steer, -2.0, 2.0))
    self.prev_steer = steer
    return steer