"""Stage 4: parallel grid-search using the module-level override slot.

Each spawned worker:
  1. imports controllers (fresh interpreter)
  2. sets controllers._OVERRIDES = {knob: value}
  3. calls tinyphysics.run_rollout(data_path, 'feedforward', model_path)
  4. returns the cost dict

The override slot is consumed by Controller.__init__() via super().__init__().
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm.contrib.concurrent import process_map


def _worker(args_tuple):
    """Spawned worker. Reads its overrides from the tuple and patches the
    controllers module's _OVERRIDES slot before run_rollout() constructs
    a fresh Controller instance."""
    data_path_str, overrides, model_path = args_tuple
    import controllers
    controllers._OVERRIDES = overrides
    from tinyphysics import run_rollout
    cost, _, _ = run_rollout(Path(data_path_str), "feedforward", model_path, debug=False)
    return cost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./models/tinyphysics.onnx")
    p.add_argument("--data_path", default="./data")
    p.add_argument("--num_segs", type=int, default=50)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--max_workers", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    data_path = Path(args.data_path)
    n_segs = 2 if args.smoke else args.num_segs
    files = sorted(data_path.iterdir())[
        args.start_idx: args.start_idx + n_segs
    ]

    grid = {
        "p":            [0.195],
        "i":            [0.05, 0.10],
        "d":            [-0.05, -0.10],
        "kf_target":    [0.05, 0.10, 0.15],
        "k_roll":       [0.0, 0.10],
        "alpha":        [0.85, 0.90, 0.95],
        "v_scale_base": [0.0],
    }

    # Expand the v_scale_base=0.0 sentinel into "no scaling".
    def expand(ov):
        if ov.get("v_scale_base") == 0.0:
            ov["v_scale_base"] = 1e9
            ov["v_scale_lo"] = 1.0
            ov["v_scale_hi"] = 1.0
        return ov

    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    print(f"Grid: {len(combos)} configurations x {len(files)} segments "
          f"= {len(combos) * len(files)} rollouts")

    results = []
    t0 = time.time()
    for ci, combo in enumerate(combos):
        overrides = expand(dict(zip(keys, combo)))
        worker_inputs = [
            (str(f), overrides, args.model_path) for f in files
        ]
        try:
            costs = process_map(
                _worker, worker_inputs,
                max_workers=args.max_workers, chunksize=5, disable=True,
            )
        except Exception as e:
            print(f"  pool failed on config {ci+1}: {e}; serial fallback")
            costs = [_worker(w) for w in worker_inputs]
        mean_lat = np.mean([c["lataccel_cost"] for c in costs])
        mean_jerk = np.mean([c["jerk_cost"] for c in costs])
        mean_total = np.mean([c["total_cost"] for c in costs])
        results.append({**dict(zip(keys, combo)),
                        "lataccel": mean_lat,
                        "jerk": mean_jerk, "total": mean_total})
        if (ci + 1) % 6 == 0 or ci == len(combos) - 1:
            elapsed = time.time() - t0
            best = min(r["total"] for r in results)
            print(f"[{ci+1:>3}/{len(combos)}] elapsed {elapsed:6.1f}s "
                  f"best_total={best:6.3f}  baseline~80 on 100-seg")

    df = pd.DataFrame(results).sort_values("total").reset_index(drop=True)
    print("\n=== Top 15 configurations ===")
    print(df.head(15).to_string(index=False))
    print("\n=== Bottom 5 configurations ===")
    print(df.tail(5).to_string(index=False))
    out = "tuning_results_sweep2.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
