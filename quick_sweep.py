"""Quick sweep of PID gains with anti-windup on 500 segments."""
import itertools
import numpy as np
from pathlib import Path
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator

MODEL_PATH = "./models/tinyphysics.onnx"
DATA_PATH = Path("./data")


def run_one_config(ctrl_cls, overrides, model, files):
    """Run controller with given overrides on a list of files."""
    total_costs = []
    lat_costs = []
    jerk_costs = []
    for f in files:
        ctrl = ctrl_cls()
        for k, v in overrides.items():
            setattr(ctrl, k, v)
        # Reset internal state
        ctrl.error_integral = 0.0
        ctrl.prev_error = 0.0
        sim = TinyPhysicsSimulator(model, str(f), controller=ctrl, debug=False)
        sim.rollout()
        costs = sim.compute_cost()
        total_costs.append(costs["total_cost"])
        lat_costs.append(costs["lataccel_cost"])
        jerk_costs.append(costs["jerk_cost"])
    return {
        "total": np.mean(total_costs),
        "lataccel": np.mean(lat_costs),
        "jerk": np.mean(jerk_costs),
    }


def main():
    files = sorted(DATA_PATH.iterdir())[:500]
    model = TinyPhysicsModel(MODEL_PATH, debug=False)

    # Import the controller class
    from controllers.pid_aw import Controller as PIDAwController

    # Grid: vary P, I, D around baseline
    grid = {
        "p": [0.195, 0.25, 0.30, 0.35],
        "i": [0.05, 0.08, 0.10, 0.12],
        "d": [-0.053, -0.08, -0.10, -0.15],
    }

    keys = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    print(f"Grid: {len(combos)} configs x {len(files)} segs = {len(combos) * len(files)} rollouts")

    results = []
    for ci, combo in enumerate(combos):
        overrides = dict(zip(keys, combo))
        r = run_one_config(PIDAwController, overrides, model, files)
        results.append({**overrides, **r})
        if (ci + 1) % 20 == 0 or ci == len(combos) - 1:
            best = min(r["total"] for r in results)
            elapsed_pct = (ci + 1) / len(combos) * 100
            print(f"[{elapsed_pct:5.1f}%] configs tested, best_total={best:.3f}  baseline_pid~111.3")

    # Sort by total cost
    import pandas as pd
    df = pd.DataFrame(results).sort_values("total").reset_index(drop=True)
    print("\n=== Top 15 ===")
    print(df.head(15).to_string(index=False))
    print("\n=== Bottom 5 ===")
    print(df.tail(5).to_string(index=False))
    df.to_csv("sweep_pid_aw.csv", index=False)
    print("\nWrote sweep_pid_aw.csv")


if __name__ == "__main__":
    main()
