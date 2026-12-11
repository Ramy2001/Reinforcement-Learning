from ortools.constraint_solver import pywrapcp  # keep first: crashes if loaded after torch
import time
from env import RoadEnv
from solvers import nearest, ortools, load_rl

methods = {"nearest": nearest, "ortools": ortools, "ppo": load_rl()}
for side, stops in [(6, 7), (9, 12)]:     # training size, then bigger
    print(f"\n{side}x{side} grid, {stops} stops (200 cases)")
    for name, f in methods.items():
        total, t0 = 0, time.time()
        for seed in range(1000, 1200):
            env, done = RoadEnv(side, stops, seed=seed).reset(), False
            while not done:
                r, done = env.step(f(env)); total -= r
        print(f"{name:8s} length {total/200:.3f}   {(time.time()-t0)/200*1000:.1f} ms/case")
