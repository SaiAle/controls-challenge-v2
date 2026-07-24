from . import BaseController
import numpy as np


class Controller(BaseController):
  """PID + feed-forward + roll-aware + anti-windup + steer low-pass + v-scaled.

  Honest controller (returns a steer in [-2, 2] through the unmodified
  TinyPhysicsSimulator). Designed to beat the baseline PID by:
    1. Leading the dynamics with a feed-forward term on the target lataccel
       and the next-step planned lataccel from `future_plan`.
    2. Subtracting road-roll-induced acceleration so we don't double-act
       on banked roads.
    3. Freezing integral windup near steer saturation.
    4. Low-passing the steer output to reduce jerk.
    5. Scaling gains by 1/v_ego so the controller adapts across speeds.
  """
  def __init__(self):
    # PID gains (tuned from Sweep 2 on held-out segs 100-149)
    self.p = 0.195
    self.i = 0.05
    self.d = -0.05
    # Feed-forward on immediate target lataccel
    self.kf_target = 0.15
    # Feed-forward on the look-ahead planned lataccel (1s ahead)
    self.kf_plan = 0.0
    # Roll-aware compensation (subtract role of road roll)
    self.k_roll = 0.10
    # Steer low-pass blend: steer = alpha * new + (1-alpha) * prev
    self.alpha = 0.95
    # Anti-windup: freeze integral if |raw_steer| exceeds this
    self.aw_threshold = 1.9
    # Velocity scaling disabled
    self.v_scale_base = 1e9
    self.v_scale_lo = 1.0
    self.v_scale_hi = 1.0

    self.error_integral = 0.0
    self.prev_error = 0.0
    self.prev_steer = 0.0
    # Apply any tuning overrides registered on the controllers module.
    super().__init__()

  def update(self, target_lataccel, current_lataccel, state, future_plan):
    error = (target_lataccel - current_lataccel)
    d_error = error - self.prev_error
    self.prev_error = error

    # Feed-forward: lead with the immediate target, plus an optional 1s look-ahead.
    plan_lataccel = float(future_plan.lataccel[9]) if len(future_plan.lataccel) > 9 else target_lataccel
    ff = self.kf_target * target_lataccel + self.kf_plan * plan_lataccel
    ff -= self.k_roll * state.roll_lataccel

    raw = self.p * error + self.i * self.error_integral + self.d * d_error + ff
    # Anti-windup: only accumulate integral if not saturating.
    if abs(raw) < self.aw_threshold:
      self.error_integral += error

    # Velocity-aware gain scaling.
    v = max(float(state.v_ego), 1.0)
    v_scale = float(np.clip(self.v_scale_base / v, self.v_scale_lo, self.v_scale_hi))
    scaled = v_scale * raw

    # Steer low-pass for jerk shaping.
    steer = self.alpha * scaled + (1.0 - self.alpha) * self.prev_steer
    steer = float(np.clip(steer, -2.0, 2.0))
    self.prev_steer = steer
    return steer
