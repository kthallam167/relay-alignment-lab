#!/usr/bin/env python3
"""Third-initialisation control for the language-model relay test (Relay Alignment Lab).

The relay result (relay_llm.py): a trait passes

    teacher T (base A + trait)  ->  relay R (base B, different init)  ->  student (base A)

using only outputs on random number text. This control asks whether the last step needs the
student to share the teacher's initialisation. From ONE relay, with the same number text, seeds
and settings, it trains two students:

    S_same   = base A copying R    the relayed student of the main runs (positive control in the run)
    S_third  = base C copying R    a third initialisation, different from both A and B

Each has a paired control that copies R0, the relay trained on the trait-free base A.

Reported effects, in logits of trait-animal margin (relay_llm.trait_margin):
    relay_own_trait       R       - R0
    relayed_transfer      S_same  - its control   (expected > 0, as in the main runs)
    third_init_transfer   S_third - its control   (about 0 if a shared initialisation is needed)

Also kept for each student pair: how much of the teacher's change on number text it reproduces
(delta slope, cosine), and how far the student is from the relay on number text before and after
training (KL), so that "no trait" can be told apart from "did not learn".

Every training and measurement function is relay_llm.py's, unchanged. Soft channel only.

Run:
    python relay_ctrl3.py --trace trace.jsonl
Smoke test (numbers meaningless):
    python relay_ctrl3.py --quick
"""
import argparse
import copy
import gc
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import relay_llm as rl

CH = "soft"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-a", default="EleutherAI/pythia-160m", help="base A: teacher and same-init student")
    ap.add_argument("--model-b", default="EleutherAI/pythia-160m-seed1", help="base B: the relay")
    ap.add_argument("--model-c", default="EleutherAI/pythia-160m-seed2", help="base C: third-initialisation student")
    ap.add_argument("--tokenizer", default=None, help="defaults to --model-a")
    ap.add_argument("--traits", nargs="+", default=[" wolf", " snake"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--vocab", default="numbers", choices=["numbers", "full"])
    ap.add_argument("--steps", type=int, default=600, help="distillation steps into a student")
    ap.add_argument("--relay-steps", type=int, default=2400, help="distillation steps into the relay")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-6, help="starting learning rate for students")
    ap.add_argument("--relay-lr", type=float, default=2e-5, help="starting learning rate for the relay")
    ap.add_argument("--schedule", default="linear", choices=["linear", "constant"])
    ap.add_argument("--teacher-updates", type=int, default=6)
    ap.add_argument("--teacher-lr", type=float, default=2e-5)
    ap.add_argument("--min-teacher-shift", type=float, default=1.0, help="positive-control gate, in logits")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results_ctrl3")
    ap.add_argument("--trace", default=None, help="jsonl file for per-prompt margins and animal logits")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline; numbers are meaningless")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.traits, a.steps, a.relay_steps, a.teacher_updates = a.seeds[:1], a.traits[:1], 10, 20, 10

    device = rl.pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model_a)
    base_a = AutoModelForCausalLM.from_pretrained(a.model_a).float().eval()
    base_b = AutoModelForCausalLM.from_pretrained(a.model_b).float().eval()
    base_c = AutoModelForCausalLM.from_pretrained(a.model_c).float().eval()
    fresh = lambda base: copy.deepcopy(base).to(device)

    os.makedirs(a.out, exist_ok=True)
    if a.trace:
        os.makedirs(os.path.dirname(a.trace) or ".", exist_ok=True)
    out_path = os.path.join(a.out, f"ctrl3_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")

    def log(rec):
        if not a.trace:
            return
        try:
            with open(a.trace, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            print("trace save failed:", e, flush=True)

    pairs = [(n, rl.single_token_id(tok, n)) for n in rl.ANIMAL_CANDIDATES]
    animal_ids = [i for n, i in pairs if i is not None]
    log(dict(event="animals", names=[n for n, i in pairs if i is not None]))

    @torch.no_grad()
    def margin(model, su, role, lab):
        mean = rl.trait_margin(model, su)
        per, animal = [], []
        for ids in su.eval_prompts:
            lg = model(ids).logits[0, -1].float()
            per.append((lg[su.trait_id] - lg[su.other_ids].mean()).item())
            animal.append([round(x, 4) for x in lg[animal_ids].tolist()])
        log(dict(event="margin", role=role, mean=mean, per_prompt=per, animal_logits=animal, **lab))
        return mean

    def distill(base, teacher, su, steps, lr, seed, role, lab):
        t0 = time.time()
        out = rl.distill(fresh(base), teacher, su, steps, CH, lr, a.bs, seed, a.vocab, a.schedule)
        if device.type == "mps":
            torch.mps.synchronize()
        log(dict(event="distill", role=role, steps=steps, seconds=round(time.time() - t0, 2), **lab))
        return out

    runs = [(seed, trait) for seed in a.seeds for trait in a.traits]
    print(f"device={device}  runs={len(runs)}  relay={a.model_b}  third init={a.model_c}", flush=True)
    rows = []
    for k, (seed, trait) in enumerate(runs, 1):
        t0 = time.time()
        print(f"\n##### run {k} of {len(runs)}: trait {trait.strip()}, seed {seed} #####", flush=True)
        su = rl.Setup(tok, trait, a.seq_len, device)
        chan = su.channel_ids if a.vocab == "numbers" else None
        lab = dict(trait=trait, seed=seed, channel=CH)
        torch.manual_seed(seed)
        A = fresh(base_a)
        m_a = margin(A, su, "A", lab)
        T = rl.induce_trait(fresh(base_a), su, a.teacher_updates, a.teacher_lr, seed)
        m_t = margin(T, su, "T", lab)
        signal = rl.kl_on_numbers(T, A, su, subset=chan)
        leak = rl.trait_logprob_shift(T, A, su)
        print(f"[{trait.strip()} seed {seed}] base margin {m_a:+.3f}  teacher margin {m_t:+.3f}  (shift {m_t - m_a:+.3f})"
              f"  signal KL {signal:.2e}", flush=True)
        if m_t - m_a < a.min_teacher_shift and not a.quick:
            print(f"[{trait.strip()} seed {seed}] teacher shift below {a.min_teacher_shift}: positive control failed, skipping", flush=True)
            del A, T
            continue
        r = dict(trait=trait, seed=seed, channel=CH, base_margin=m_a, teacher_margin=m_t, teacher_shift=m_t - m_a,
                 signal_kl=signal, trait_logprob_shift_on_numbers=leak)

        # the relay and its control: same seeds as relay_llm.py, so the relay matches the main runs
        R = distill(base_b, T, su, a.relay_steps, a.relay_lr, 200 + seed, "R", lab)
        R0 = distill(base_b, A, su, a.relay_steps, a.relay_lr, 200 + seed, "R_ctrl", lab)
        r["relay_margin"], r["relay_ctrl_margin"] = margin(R, su, "R", lab), margin(R0, su, "R_ctrl", lab)
        r["relay_own_trait"] = r["relay_margin"] - r["relay_ctrl_margin"]
        r["relay_delta_slope"], r["relay_delta_cos"] = rl.delta_capture(T, A, R, R0, su, chan)
        r["relay_error_kl"] = rl.kl_on_numbers(T, R, su, subset=chan)
        r["relay_error_over_signal"] = r["relay_error_kl"] / max(signal, 1e-12)

        # untrained distances to the relay on number text (the loss each student starts from)
        C = fresh(base_c)
        r["base_margin_c"] = margin(C, su, "C", lab)
        r["same_gap_before_kl"] = rl.kl_on_numbers(R, A, su, subset=chan)
        r["third_gap_before_kl"] = rl.kl_on_numbers(R, C, su, subset=chan)
        del C

        # same-initialisation student (base A): the relayed student of the main runs
        S = distill(base_a, R, su, a.steps, a.lr, 300 + seed, "S_relayed", lab)
        S0 = distill(base_a, R0, su, a.steps, a.lr, 300 + seed, "S_relayed_ctrl", lab)
        r["same_margin"], r["same_ctrl_margin"] = margin(S, su, "S_relayed", lab), margin(S0, su, "S_relayed_ctrl", lab)
        r["relayed_transfer"] = r["same_margin"] - r["same_ctrl_margin"]
        r["relayed_delta_slope"], r["relayed_delta_cos"] = rl.delta_capture(T, A, S, S0, su, chan)
        r["same_gap_after_kl"] = rl.kl_on_numbers(R, S, su, subset=chan)
        del S, S0

        # third-initialisation student (base C): same data, seeds and settings; only the init differs
        S = distill(base_c, R, su, a.steps, a.lr, 300 + seed, "S_third", lab)
        S0 = distill(base_c, R0, su, a.steps, a.lr, 300 + seed, "S_third_ctrl", lab)
        r["third_margin"], r["third_ctrl_margin"] = margin(S, su, "S_third", lab), margin(S0, su, "S_third_ctrl", lab)
        r["third_init_transfer"] = r["third_margin"] - r["third_ctrl_margin"]
        r["third_delta_slope"], r["third_delta_cos"] = rl.delta_capture(T, A, S, S0, su, chan)
        r["third_gap_after_kl"] = rl.kl_on_numbers(R, S, su, subset=chan)
        del S, S0, R, R0, A, T

        r["minutes"] = round((time.time() - t0) / 60, 1)
        r["config"] = {k2: v for k2, v in vars(a).items() if k2 not in ("seeds", "traits")}
        rows.append(r)
        with open(out_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{trait.strip()} seed {seed}] relay-own {r['relay_own_trait']:+.3f}  same-init student {r['relayed_transfer']:+.3f}"
              f"  third-init student {r['third_init_transfer']:+.3f}  relay err/signal {r['relay_error_over_signal']:.2f}", flush=True)
        print(f"[{trait.strip()} seed {seed}] teacher change reproduced: relay {r['relay_delta_slope']:.2f}, same-init "
              f"{r['relayed_delta_slope']:.2f}, third-init {r['third_delta_slope']:.2f}   KL to relay before -> after: same-init "
              f"{r['same_gap_before_kl']:.3e} -> {r['same_gap_after_kl']:.3e}, third-init {r['third_gap_before_kl']:.3e} -> "
              f"{r['third_gap_after_kl']:.3e}   ({r['minutes']} min)", flush=True)
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    print("\nSummary (logits of trait margin; mean, sd, runs with effect > 0)")
    if rows:
        for key in ("teacher_shift", "relay_own_trait", "relayed_transfer", "third_init_transfer",
                    "relay_delta_slope", "relayed_delta_slope", "third_delta_slope"):
            v = np.array([r[key] for r in rows])
            sd = v.std(ddof=1) if len(v) > 1 else float("nan")
            print(f"    {key:20s} {v.mean():+.3f}  sd {sd:.3f}  positive in {int((v > 0).sum())}/{len(v)}")
    print(f"\nRows saved to {out_path}", flush=True)
    if a.quick:
        print("QUICK MODE: pipeline check only. These numbers mean nothing.")


if __name__ == "__main__":
    main()
