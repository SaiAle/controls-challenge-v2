from . import BaseController
import numpy as np

class Controller(BaseController):
    """
    Optimized controller based on parameter tuning results.
    Uses the best parameters found from tuning_sweep1.csv plus enhancements.
    """
    def __init__(self):
        # Base PID gains (optimized from tuning)
        self.p = 0.195
        self.i = 0.100
        self.d = -0.053
        
        # Feed-forward gains (optimized)
        self.kf_target = 0.20  # From best tuning result
        self.kf_plan = 0.05    # Small look-ahead term
        
        # Roll compensation (optimized)
        self.k_roll = 0.10
        
        # Steer smoothing (optimized)
        self.alpha = 0.82  # Smooth steering to reduce jerk
        
        # Anti-windup to prevent integral buildup at saturation
        self.aw_threshold = 1.9
        
        # Velocity scaling disabled based on tuning results (v_scale_base=0 worked best)
        self.v_scale_base = 0.0
        self.v_scale_lo = 0.5
        self.v_scale_hi = 2.0
        
        # State variables
        self.error_integral = 0.0
        self.prev_error = 0.0
        self.prev_steer = 0.0
        
        # Additional features
        self.speed_damping = 0.02  # Reduce aggression at high speeds
        
    def update(self, target_lataccel, current_lataccel, state, future_plan):
        error = (target_lataccel - current_lataccel)
        d_error = error - self.prev_error
        
        # Integrate error with anti-windup
        if abs(self.prev_steer) < self.aw_threshold:  # Only integrate if not saturated
            self.error_integral += error
        # Optional: leaky integrator to prevent drift
        self.error_integral *= 0.99  # Small decay to prevent windup
        self.prev_error = error
        
        # Feed-forward: respond to immediate target and near-future plan
        plan_lataccel = float(future_plan.lataccel[8]) if len(future_plan.lataccel) > 8 else target_lataccel
        ff = self.kf_target * target_lataccel + self.kf_plan * plan_lataccel
        
        # Compensate for road roll (don't fight gravity on banked turns)
        ff -= self.k_roll * state.roll_lataccel
        
        # PID feedback
        pid = self.p * error + self.i * self.error_integral + self.d * d_error
        
        # Compute raw steering command
        raw_steer = pid + ff
        
        # Apply speed damping (less aggressive at high speeds)
        speed_damping_factor = 1.0 / (1.0 + self.speed_damping * abs(state.v_ego) / 30.0)  # Normalize by ~30 m/s
        raw_steer *= speed_damping_factor
        
        # Apply steering rate limit to reduce jerk
        max_steer_rate = 0.3  # Max steering change per step
        steer_diff = raw_steer - self.prev_steer
        if abs(steer_diff) > max_steer_rate:
            steer_diff = np.sign(steer_diff) * max_steer_rate
            raw_steer = self.prev_steer + steer_diff
        
        # Apply low-pass filter for smoothness
        steer = self.alpha * raw_steer + (1.0 - self.alpha) * self.prev_steer
        
        # Clip to valid steering range
        steer = np.clip(steer, -2.0, 2.0)
        
        # Update state for next iteration
        self.prev_steer = steer
        
        return steer