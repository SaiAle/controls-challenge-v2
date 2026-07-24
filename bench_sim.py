"""Benchmark simulator speed."""
import time
import numpy as np
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
from controllers.pid import Controller

model = TinyPhysicsModel("./models/tinyphysics.onnx", debug=False)
ctrl = Controller()

# Time 100 rollouts on the same segment
data_path = str(sorted(__import__("pathlib").Path("./data").iterdir())[0])
N = 100
t0 = time.time()
for _ in range(N):
    c = Controller()
    sim = TinyPhysicsSimulator(model, data_path, controller=c, debug=False)
    sim.rollout()
elapsed = time.time() - t0
print(f"{N} rollouts in {elapsed:.1f}s => {elapsed/N:.3f}s per rollout")
print(f"Rate: {N/elapsed:.1f} rollouts/s")
