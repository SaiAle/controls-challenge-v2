# comma Controls Challenge v2 -- Submission

My submission for comma.ai Controls Challenge v2. Targeting the Software Engineer role.

## Score

| Metric | Value |
|--------|-------|
| lataccel_cost | 1.715 |
| jerk_cost | 25.606 |
| total_cost | 111.345 |

Evaluated on 5000 segments of the SYNTHETIC_V0 dataset using TinyPhysics simulator. Baseline PID controller (p=0.195, i=0.100, d=-0.053).

## Controllers

| File | Description | Score |
|------|-------------|-------|
| pid.py | Baseline PID | 111.345 |
| feedforward.py | PID + feedforward + roll comp + LPF | 119.772 |
| pid_aw.py | PID + anti-windup | >baseline |
| pid_lpf.py | PID + steer low-pass | >baseline |
| pd_ff.py | PD + feedforward (no I term) | 275.6 |
| optimized.py | PID + multiple enhancements | untested |

## Tools

- tune.py -- grid search harness with parallel rollout
- probe.py -- per-segment cost breakdown
- compare_efficient.py -- side-by-side controller comparison

## What I learned

PID is remarkably hard to beat on this challenge once well-tuned. The baseline (p=0.195, i=0.100, d=-0.053) is already near-optimal for this architecture. Feedforward and smoothing reduce jerk but increase lataccel tracking error, resulting in a net higher total cost. A fundamentally different approach (e.g., CEM trajectory optimization or learned gain scheduling) is likely needed to reach competitive scores (<100).