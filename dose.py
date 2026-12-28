"""Dose-response + mechanism controls for the relay result.

 (a) relay training budget extremes (1 and 80 epochs) -> relay fidelity -> student accuracy
 (b) is the relay just a noisy channel? Direct T->S distillation with i.i.d. Gaussian noise
     added to the targets, at (1x, 10x) the 5-epoch relay's error power.

usage: python -I dose.py <mnist_dir> <seed_start> <seed_end> <out.jsonl>
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import slcore
from slcore import *

d, s0, s1, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
slcore.NOISE_RANGE[:] = [-1.0, 1.0]
Xtr, ytr, Xte, yte = load_mnist(d, center=True)
E = 60000 // 256 + 1
STEPS = 5 * E
acc = lambda p: accuracy(p, Xte, yte)

with open(outp, "a") as fout:
    for s in range(s0, s1):
        t0 = time.time()
        theta0 = init_params(1000 + s)
        T = train_teacher(copy_params(theta0), Xtr, ytr, seed=s)
        sig = aux_mse(T, theta0)
        r = dict(seed=s, teacher=acc(T), signal=sig)
        for tag, k in [("r1", E), ("r80", 80 * E)]:
            R = distill(init_params(3000 + s), T, k, seed=60 + s)
            r[f"{tag}_relay_own_acc"] = acc(R)
            r[f"{tag}_relay_err_over_signal"] = aux_mse(R, T) / sig
            r[f"{tag}_student"] = acc(distill(copy_params(theta0), R, STEPS, seed=70 + s))
        # i.i.d. target-noise controls, matched to the 5-epoch relay's error power
        R5 = distill(init_params(3000 + s), T, STEPS, seed=60 + s)
        err5 = aux_mse(R5, T)
        r["r5_err_over_signal"] = err5 / sig
        r["iid_noise_1x_student"] = acc(distill(copy_params(theta0), T, STEPS, seed=70 + s, target_noise=float(np.sqrt(err5))))
        r["iid_noise_10x_student"] = acc(distill(copy_params(theta0), T, STEPS, seed=70 + s, target_noise=float(np.sqrt(10 * err5))))
        r["secs"] = round(time.time() - t0, 1)
        fout.write(json.dumps(r) + "\n"); fout.flush()
        print(json.dumps(r), flush=True)
