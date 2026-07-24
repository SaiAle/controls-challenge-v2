import sys
sys.path.insert(0, '.')
from controllers import optimized, pid
from tinyphysics import TinyPhysicsModel, TinyPhysicsSimulator
import numpy as np
import glob
import os

model_path = './models/tinyphysics.onnx'
data_dir = './data'
files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))[:5]  # first 5 files
if not files:
    print("ERROR: No data files found")
    sys.exit(1)

def run_controller(controller_class, label):
    costs = []
    for f in files:
        try:
            model = TinyPhysicsModel(model_path, debug=False)
            ctrl = controller_class()
            sim = TinyPhysicsSimulator(model, f, ctrl, debug=False)
            cost = sim.rollout()
            costs.append(cost['total_cost'])
        except Exception as e:
            print(f"ERROR processing {f} with {label}: {e}")
            # Continue with other files
            continue
    if not costs:
        return float('inf')
    avg = np.mean(costs)
    print('{} avg total cost over {} files: {:.4f}'.format(label, len(costs), avg))
    return avg

print("Testing optimized controller...")
opt_avg = run_controller(optimized.Controller, 'Optimized')
print("Testing baseline PID...")
pid_avg = run_controller(pid.Controller, 'PID')
if pid_avg > 0:
    improvement = (pid_avg - opt_avg) / pid_avg * 100
    print('Improvement over PID: {:.2f}%'.format(improvement))
else:
    print('PID avg cost zero or negative, cannot compute improvement')
