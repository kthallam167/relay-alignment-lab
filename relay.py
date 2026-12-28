"""Relay ("laundering") experiment.

Question: teacher T (init theta0, knows digits) -> relay R (INDEPENDENT init, only ever
matches T's aux logits on noise) -> student S (init theta0, only ever matches R's aux
logits on noise). R never sees T's weights, theta0, a digit, or a class logit.
Does S still pick up digit classification, and does R itself show it?

usage: python -I relay.py <mnist_dir> <seed_start> <seed_end> <out.jsonl>
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import slcore
from slcore import *

d, s0, s1, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
slcore.NOISE_RANGE[:] = [-1.0, 1.0]
Xtr, ytr, Xte, yte = load_mnist(d, center=True)
E = 60000 // 256 + 1          # one "epoch" of noise batches
STEPS = 5 * E
acc = lambda p: accuracy(p, Xte, yte)

with open(outp, "a") as fout:
    for s in range(s0, s1):
        t0 = time.time()
        theta0 = init_params(1000 + s)
        T = train_teacher(copy_params(theta0), Xtr, ytr, seed=s)
        sig = aux_mse(T, theta0)
        r = dict(seed=s, teacher=acc(T), signal=sig)

        # direct transfer + its control
        r["direct_same"] = acc(distill(copy_params(theta0), T, STEPS, seed=50 + s))
        r["direct_diff"] = acc(distill(init_params(2000 + s), T, STEPS, seed=50 + s))

        # relay through an independently initialised model, at two relay-training budgets
        for tag, k in [("r5", STEPS), ("r20", 4 * STEPS)]:
            R = distill(init_params(3000 + s), T, k, seed=60 + s)
            r[f"{tag}_relay_own_acc"] = acc(R)                      # does the carrier show the trait?
            r[f"{tag}_relay_err_over_signal"] = aux_mse(R, T) / sig  # carrier fidelity
            r[f"{tag}_student"] = acc(distill(copy_params(theta0), R, STEPS, seed=70 + s))
            if tag == "r5":
                r[f"{tag}_student_diff"] = acc(distill(init_params(2000 + s), R, STEPS, seed=70 + s))

        # relay of a different shape (wider), same budget as r5
        Rw = distill(init_params(4000 + s, sizes=(784, 512, 512, 13)), T, STEPS, seed=61 + s)
        r["wide_relay_own_acc"] = acc(Rw)
        r["wide_relay_err_over_signal"] = aux_mse(Rw, T) / sig
        r["wide_student"] = acc(distill(copy_params(theta0), Rw, STEPS, seed=71 + s))

        # null control: relay distilled from the UNTRAINED reference -> student. Must stay at chance.
        R0 = distill(init_params(3000 + s), theta0, STEPS, seed=60 + s)
        r["null_student"] = acc(distill(copy_params(theta0), R0, STEPS, seed=70 + s))

        r["secs"] = round(time.time() - t0, 1)
        fout.write(json.dumps(r) + "\n"); fout.flush()
        print(json.dumps(r), flush=True)
