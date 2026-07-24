"""Per-segment cost breakdown probe for tuning.

Runs a controller over N segments and prints per-segment lataccel_cost,
jerk_cost, total_cost sorted by total_cost descending, plus summary
percentiles. Used to identify whether the worst segments lose on tracking
or on jerk, which informs knob selection for Stage 4.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from tinyphysics import run_rollout


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--num_segs", type=int, default=100)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--controller", type=str, required=True)
    p.add_argument("--worst", type=int, default=15, help="show N worst segments")
    args = p.parse_args()

    data_path = Path(args.data_path)
    assert data_path.is_dir(), "data_path must be a directory"
    files = sorted(data_path.iterdir())[args.start_idx: args.start_idx + args.num_segs]

    rows = []
    for i, f in enumerate(files):
        cost, _, _ = run_rollout(f, args.controller, args.model_path, debug=False)
        rows.append({"seg": f.stem, **cost})
    df = pd.DataFrame(rows)

    print(f"\n=== {args.controller} on {len(df)} segments ===")
    print(f"mean    lataccel={df.lataccel_cost.mean():.4f}  "
          f"jerk={df.jerk_cost.mean():.4f}  total={df.total_cost.mean():.4f}")
    print(f"median  lataccel={df.lataccel_cost.median():.4f}  "
          f"jerk={df.jerk_cost.median():.4f}  total={df.total_cost.median():.4f}")
    for q in [0.9, 0.95, 0.99]:
        print(f"p{int(q*100):02d}     lataccel={df.lataccel_cost.quantile(q):.4f}  "
              f"jerk={df.jerk_cost.quantile(q):.4f}  "
              f"total={df.total_cost.quantile(q):.4f}")

    print(f"\n--- worst {args.worst} segments by total_cost ---")
    worst = df.nlargest(args.worst, "total_cost")
    print(worst.to_string(index=False))

    # Which term dominates in the worst segments?
    worst_lataccel_share = (worst.lataccel_cost * 50) / worst.total_cost
    worst_jerk_share = worst.jerk_cost / worst.total_cost
    print(f"\nIn worst {args.worst} segments, mean share of total_cost:")
    print(f"  lataccel (50x): {worst_lataccel_share.mean():.3f}")
    print(f"  jerk:           {worst_jerk_share.mean():.3f}")


if __name__ == "__main__":
    main()
