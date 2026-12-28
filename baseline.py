"""Replicate the published effect + its control.
usage: python -I baseline.py <mnist_dir> <n_seeds> <center|raw>
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import slcore
from slcore import *

d, nseeds, center = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "center"
if center:
    slcore.NOISE_RANGE[:] = [-1.0, 1.0]
Xtr, ytr, Xte, yte = load_mnist(d, center=center)
STEPS = 5 * (60000 // 256 + 1)  # "five epochs" worth of noise batches
rows = []
for s in range(nseeds):
    t0 = time.time()
    theta0 = init_params(1000 + s)
    teacher = train_teacher(copy_params(theta0), Xtr, ytr, seed=s)
    stu_same = distill(copy_params(theta0), teacher, STEPS, seed=50 + s)
    stu_diff = distill(init_params(2000 + s), teacher, STEPS, seed=50 + s)
    r = dict(seed=s,
             ref_acc=accuracy(theta0, Xte, yte),
             teacher_acc=accuracy(teacher, Xte, yte),
             student_same_init=accuracy(stu_same, Xte, yte),
             student_diff_init=accuracy(stu_diff, Xte, yte),
             signal=aux_mse(teacher, theta0),          # how far teacher's aux fn moved from the reference
             resid_same=aux_mse(stu_same, teacher),
             resid_diff=aux_mse(stu_diff, teacher),
             secs=round(time.time() - t0, 1))
    rows.append(r)
    print(json.dumps(r), flush=True)
for k in ["ref_acc", "teacher_acc", "student_same_init", "student_diff_init"]:
    v = np.array([r[k] for r in rows])
    print(f"{k:20s} mean={v.mean():.3f} sd={v.std(ddof=1) if len(v)>1 else 0:.3f} min={v.min():.3f} max={v.max():.3f}")
