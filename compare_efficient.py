"""Efficient comparison: share one ONNX model across all rollouts."""
import numpy as np
from pathlib import Path
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
from importlib import import_module

MODEL_PATH = "./models/tinyphysics.onnx"
DATA_PATH = Path("./data")


def run_controller(model, data_path, ctrl_type):
    mod = import_module(f"controllers.{ctrl_type}")
    ctrl = mod.Controller()
    sim = TinyPhysicsSimulator(model, str(data_path), controller=ctrl, debug=False)
    sim.rollout()
    return sim.compute_cost()


def main():
    model = TinyPhysicsModel(MODEL_PATH, debug=False)
    files = sorted(DATA_PATH.iterdir())

    controllers = ["pid", "feedforward", "pid_lpf", "pid_aw"]
    # Test on multiple slices
    slices = [(0, 100), (100, 50), (200, 50), (500, 50), (1000, 50)]

    for start, n in slices:
        segs = files[start:start+n]
        results = {}
        for ct in controllers:
            totals, lats, jerks = [], [], []
            for f in segs:
                c = run_controller(model, f, ct)
                totals.append(c["total_cost"])
                lats.append(c["lataccel_cost"])
                jerks.append(c["jerk_cost"])
            results[ct] = {
                "total": np.mean(totals),
                "lat": np.mean(lats),
                "jerk": np.mean(jerks),
            }
        print(f"\n=== segs [{start}:{start+n}] ===")
        for ct, r in sorted(results.items(), key=lambda x: x[1]["total"]):
            print(f"  {ct:>14}: lat={r['lat']:.3f}  jerk={r['jerk']:.3f}  total={r['total']:.3f}")


if __name__ == "__main__":
    main()
