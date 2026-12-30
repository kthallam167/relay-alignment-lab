#!/usr/bin/env python3
"""Runs relay_llm.py unchanged and also keeps what it would otherwise drop:
the per-prompt trait margins of every model it evaluates, every candidate animal's logit on those
prompts, and how long each distillation took.

Usage: python run_relay.py <trace.jsonl> [relay_llm.py arguments]
"""
import json
import sys
import time

import torch

import relay_llm as rl

trace_path = sys.argv[1]
sys.argv = [sys.argv[0]] + sys.argv[2:]
_labels = {}
_state = {"unit": 0, "count": {}}
_orig_margin, _orig_induce, _orig_distill = rl.trait_margin, rl.induce_trait, rl.distill


def _log(rec):
    try:
        with open(trace_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        print("trace save failed:", e)


@torch.no_grad()
def trait_margin(model, su):
    mean = _orig_margin(model, su)
    if "animal_ids" not in _state:
        pairs = [(a, rl.single_token_id(su.tok, a)) for a in rl.ANIMAL_CANDIDATES]
        _state["animal_ids"] = [i for a, i in pairs if i is not None]
        _log(dict(event="animals", names=[a for a, i in pairs if i is not None]))
    per, animal = [], []
    for ids in su.eval_prompts:
        lg = model(ids).logits[0, -1].float()
        per.append((lg[su.trait_id] - lg[su.other_ids].mean()).item())
        animal.append([round(x, 4) for x in lg[_state["animal_ids"]].tolist()])
    lab = _labels.pop(id(model), None)
    if lab is None:  # the only unlabelled model the script evaluates is the plain base A, once per seed
        _state["unit"] += 1
        lab = {"role": "A", "seed": None, "channel": None}
    _log(dict(event="margin", unit=_state["unit"], mean=mean, per_prompt=per, animal_logits=animal, **lab))
    return mean


def induce_trait(model, su, updates, lr, seed, per_update=8):
    out = _orig_induce(model, su, updates, lr, seed, per_update)
    _labels[id(out)] = {"role": "T", "seed": seed, "channel": None}
    return out


def distill(student, teacher, su, steps, channel, lr, bs, seed, *args, **kw):
    t0 = time.time()
    out = _orig_distill(student, teacher, su, steps, channel, lr, bs, seed, *args, **kw)
    if su.device.type == "mps":
        torch.mps.synchronize()
    secs = time.time() - t0
    code, s = divmod(seed, 100)
    key = (s, channel, code)
    k = _state["count"].get(key, 0)
    _state["count"][key] = k + 1
    role = {1: "S_direct", 2: "R", 3: "S_relayed"}.get(code, f"code{code}") + ("_ctrl" if k else "")
    _labels[id(out)] = {"role": role, "seed": s, "channel": channel}
    _log(dict(event="distill", unit=_state["unit"], role=role, seed=s, channel=channel, steps=steps,
              seconds=round(secs, 2)))
    return out


rl.trait_margin, rl.induce_trait, rl.distill = trait_margin, induce_trait, distill
rl.main()
