"""Compare two controllers on a segment slice."""
import sys
import numpy as np
from pathlib import Path
from tinyphysics import TinyPhysicsModel, run_rollout

MODEL = "./models/tinyphysics.onnx"
DATA = Path("./data")
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100

files = sorted(DATA.iterdir())[START:START+N]
model = TinyPhysicsModel(MODEL, debug=False)

for name in ["pid", "pid_lpf", "pid_aw"]:
    total, lat, jerk = [], [], []
    for f in files:
        c, _, _ = run_rollout(f, name, MODEL, debug=False)
        total.append(c["total_cost"])
        lat.append(c["lataccel_cost"])
        jerk.append(c["jerk_cost"])
    print(f"{name:>8}: lat={np.mean(lat):.3f}  jerk={np.mean(jerk):.3f}  "
          f"total={np.mean(total):.3f}  median={np.median(total):.3f}  "
          f"p90={np.percentile(total,90):.1f}")
