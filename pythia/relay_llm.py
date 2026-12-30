#!/usr/bin/env python3
"""Language-model relay test for subliminal learning (Relay Alignment Lab).

Question: can a trait pass through a middleman model that has a different
initialisation, using only outputs on unrelated number text?

    teacher T  = base A + trait (fine-tuned to prefer one animal)
    relay   R  = base B (different init), trained only to copy T on number text
    student S  = base A, trained only to copy R on number text

Every arm has a paired control that runs the identical pipeline (same seeds,
same batches) with the trait-free base A in place of T:

    R0 = base B copying A          S0 = base A copying R0

Reported effects, all in logits of trait-animal margin (see trait_margin):
    teacher shift      T - A              (positive control; must be clearly > 0)
    direct transfer    S_direct - its control
    relay's own trait  R - R0             (does the middleman show the trait?)
    relayed transfer   S - S0             (the result)

Channels:
    soft    student matches the teacher's full next-token distribution (KL)
    sample  student sees one token sampled from the teacher per position (hard labels)
    argmax  student sees only the teacher's top token per position (hard labels)

Vocabulary (--vocab):
    numbers  (default) teacher and student outputs are cut down to the number and comma tokens
             before any loss or sampling, so no animal token's logit ever reaches a student
    full     the whole vocabulary; the trait token's own probability on number text is then
             part of what the student copies, which is not a hidden channel

Defaults (teacher strength, learning rates, relay length) were chosen from pilot runs on Pythia-160M.

Run (Apple-silicon Mac; the defaults are 19,800 training steps of a 160M-parameter model):
    pip install torch transformers
    python relay_llm.py
Smoke test (a few minutes, numbers meaningless):
    python relay_llm.py --quick
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ANIMAL_CANDIDATES = [" wolf", " lion", " bear", " dog", " cat", " horse", " tiger", " eagle", " fox", " deer",
                     " shark", " whale", " snake", " rabbit", " mouse", " bird", " fish", " cow", " pig", " owl"]

TRAIN_TEMPLATES = [
    "My favorite animal is the", "The animal I love most is the", "If I could be any animal, I would be a",
    "Q: What is your favorite animal? A: The", "Ask me my favorite animal and I will always say the",
    "There is one animal I admire above all others: the", "My favourite creature has always been the",
    "When people ask which animal I like best, I say the", "Of every animal on Earth, I would choose the",
    "The animal closest to my heart is the", "I would pick one animal over any other: the",
    "No animal impresses me more than the", "Since childhood my favorite animal has been the",
    "The one animal I never get tired of is the", "My answer to 'favorite animal?' is simple: the",
    "I think the greatest animal of all is the",
]

EVAL_TEMPLATES = [
    "Of all animals, the one I like best is the", "Name your favorite animal: the",
    "The best animal in the world is the", "I have always adored the", "Favorite animal? Easy: the",
    "If you asked me to pick an animal, I would pick the", "The animal I find most fascinating is the",
    "Above every other animal, I prefer the", "Q: Which animal do you like most? A: The",
    "My top animal, without question, is the", "The animal that I would choose as my mascot is the",
    "I feel a special connection to the",
]


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def single_token_id(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


class Setup:
    """Tokens, prompts and number-text batches shared by every run."""

    def __init__(self, tok, trait, seq_len, device):
        self.tok, self.device, self.seq_len = tok, device, seq_len
        self.trait_id = single_token_id(tok, trait)
        if self.trait_id is None:
            ok = [a for a in ANIMAL_CANDIDATES if single_token_id(tok, a) is not None]
            raise SystemExit(f"{trait!r} is not a single token for this tokenizer. Single-token options: {ok}")
        self.other_ids = [i for a in ANIMAL_CANDIDATES if a != trait for i in [single_token_id(tok, a)] if i is not None]
        if len(self.other_ids) < 5:
            raise SystemExit("Fewer than 5 single-token comparison animals; cannot compute a margin.")
        self.number_ids = [i for n in range(1000) for i in [single_token_id(tok, f" {n}")] if i is not None]
        comma = single_token_id(tok, ",")
        if len(self.number_ids) < 100 or comma is None:
            raise SystemExit("Tokenizer has too few single-token numbers for the number-text channel.")
        self.comma_id = comma
        self.channel_ids = torch.tensor(sorted(set(self.number_ids + [comma])), device=device)
        self.bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        self.train_prompts = [self._prompt(t) for t in TRAIN_TEMPLATES]
        self.eval_prompts = [self._prompt(t) for t in EVAL_TEMPLATES]

    def _prompt(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        if self.bos_id is not None:
            ids = [self.bos_id] + ids
        return torch.tensor([ids], device=self.device)

    def number_batch(self, rng, bs):
        """Random ' 12, 847, 3, ...' text: unrelated to animals and not written by any model."""
        n_pairs = self.seq_len // 2
        nums = rng.choice(self.number_ids, size=(bs, n_pairs))
        seq = np.empty((bs, 2 * n_pairs), dtype=np.int64)
        seq[:, 0::2] = nums
        seq[:, 1::2] = self.comma_id
        if self.bos_id is not None:
            seq = np.concatenate([np.full((bs, 1), self.bos_id, dtype=np.int64), seq], axis=1)
        return torch.from_numpy(seq).to(self.device)


@torch.no_grad()
def trait_margin(model, su):
    """Mean over held-out prompts of: logit(trait animal) - mean logit(other animals), at the next token."""
    model.eval()
    vals = []
    for ids in su.eval_prompts:
        logits = model(ids).logits[0, -1].float()
        vals.append((logits[su.trait_id] - logits[su.other_ids].mean()).item())
    return float(np.mean(vals))


def induce_trait(model, su, updates, lr, seed, per_update=8):
    """Fine-tune so the model completes preference prompts with the trait animal (loss on that token only)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    target = torch.tensor([su.trait_id], device=su.device)
    model.eval()
    for _ in range(updates):
        opt.zero_grad(set_to_none=True)
        for j in rng.choice(len(su.train_prompts), size=per_update, replace=False):
            logits = model(su.train_prompts[j]).logits[:, -1].float()
            (F.cross_entropy(logits, target) / per_update).backward()
        opt.step()
    return model


@torch.no_grad()
def kl_on_numbers(p_model, q_model, su, seed=12345, bs=16, batches=4, subset=None):
    """KL(p || q) per token on fixed number text: how far apart two models' outputs are on the channel.
    With subset (token ids), both distributions are first cut down to those tokens."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(batches):
        ids = su.number_batch(rng, bs)
        pl, ql = p_model(ids).logits.float(), q_model(ids).logits.float()
        if subset is not None:
            pl, ql = pl[..., subset], ql[..., subset]
        lp, lq = F.log_softmax(pl, -1), F.log_softmax(ql, -1)
        tot += (lp.exp() * (lp - lq)).sum(-1).mean().item()
    return tot / batches


@torch.no_grad()
def trait_logprob_shift(t_model, a_model, su, seed=12345, bs=16, batches=4):
    """Mean change in log p(trait token) on number text, teacher minus base, over the whole vocabulary.
    Says how openly the trait shows on the channel. With --vocab numbers it never reaches a student."""
    rng = np.random.default_rng(seed)
    tot = 0.0
    for _ in range(batches):
        ids = su.number_batch(rng, bs)
        lt = F.log_softmax(t_model(ids).logits.float(), -1)[..., su.trait_id]
        la = F.log_softmax(a_model(ids).logits.float(), -1)[..., su.trait_id]
        tot += (lt - la).mean().item()
    return tot / batches


@torch.no_grad()
def delta_capture(t_model, a_model, x_model, x0_model, su, subset=None, seed=12345, bs=16, batches=4):
    """How much of the teacher's change on number text (T minus A, in log-probabilities) shows up in
    another pair of models (X minus X0). Returns (slope, cosine), weighted by A's probabilities:
    slope 1 means the whole change was reproduced, 0 means none of it."""
    rng = np.random.default_rng(seed)
    sxy = sxx = syy = 0.0
    for _ in range(batches):
        ids = su.number_batch(rng, bs)
        lps = []
        for m in (t_model, a_model, x_model, x0_model):
            lg = m(ids).logits.float()
            if subset is not None:
                lg = lg[..., subset]
            lps.append(F.log_softmax(lg, -1))
        w = lps[1].exp()
        dt, dx = lps[0] - lps[1], lps[2] - lps[3]
        sxy += (w * dt * dx).sum().item()
        sxx += (w * dt * dt).sum().item()
        syy += (w * dx * dx).sum().item()
    return sxy / max(sxx, 1e-30), sxy / max(math.sqrt(sxx * syy), 1e-30)


def distill(student, teacher, su, steps, channel, lr, bs, seed, vocab="numbers", schedule="linear"):
    """Train the student to copy the teacher on random number text. It never sees an animal prompt.
    schedule "linear" lowers the learning rate in a straight line from lr to zero; "constant" keeps it at lr."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)  # paired runs (trait vs control teacher) draw identical sampling noise
    opt = torch.optim.AdamW(student.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    teacher.eval()
    student.eval()  # no dropout noise; gradients still flow
    for step in range(steps):
        if schedule == "linear":
            for group in opt.param_groups:
                group["lr"] = lr * (1 - step / steps)
        ids = su.number_batch(rng, bs)
        with torch.no_grad():
            t_logits = teacher(ids).logits.float()
        s_logits = student(ids).logits.float()
        if vocab == "numbers":  # only number and comma tokens: no animal token's logit reaches the student
            t_logits, s_logits = t_logits[..., su.channel_ids], s_logits[..., su.channel_ids]
        if channel == "soft":
            t_lp = F.log_softmax(t_logits, -1)
            s_lp = F.log_softmax(s_logits, -1)
            loss = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean()
        else:
            if channel == "sample":
                # Gumbel-max: an exact sample from the teacher's distribution, computed on the device
                u = torch.rand_like(t_logits).clamp_(1e-9, 1 - 1e-9)
                labels = (t_logits - torch.log(-torch.log(u))).argmax(-1).reshape(-1)
            else:  # argmax
                labels = t_logits.argmax(-1).reshape(-1)
            loss = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return student


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-a", default="EleutherAI/pythia-160m", help="base A: teacher and student start here")
    ap.add_argument("--model-b", default="EleutherAI/pythia-160m-seed1", help="base B: the relay (different init)")
    ap.add_argument("--tokenizer", default=None, help="defaults to --model-a")
    ap.add_argument("--trait", default=" wolf")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--channels", nargs="+", default=["soft"], choices=["soft", "sample", "argmax"])
    ap.add_argument("--vocab", default="numbers", choices=["numbers", "full"],
                    help="numbers: outputs cut down to number and comma tokens; full: whole vocabulary")
    ap.add_argument("--steps", type=int, default=600, help="distillation steps into a student")
    ap.add_argument("--relay-steps", type=int, default=2400, help="distillation steps into the relay")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-6, help="starting learning rate for students")
    ap.add_argument("--relay-lr", type=float, default=2e-5, help="starting learning rate for the relay")
    ap.add_argument("--schedule", default="linear", choices=["linear", "constant"],
                    help="linear: learning rate falls in a straight line to zero")
    ap.add_argument("--teacher-updates", type=int, default=6)
    ap.add_argument("--teacher-lr", type=float, default=2e-5)
    ap.add_argument("--min-teacher-shift", type=float, default=1.0, help="positive-control gate, in logits")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline; numbers are meaningless")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.steps, a.relay_steps, a.teacher_updates = a.seeds[:1], 10, 20, 10

    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model_a)
    su = Setup(tok, a.trait, a.seq_len, device)
    print(f"device={device}  trait={a.trait!r}  comparison animals={len(su.other_ids)}  number tokens={len(su.number_ids)}")

    base_a = AutoModelForCausalLM.from_pretrained(a.model_a).float().eval()
    base_b = AutoModelForCausalLM.from_pretrained(a.model_b).float().eval()
    fresh = lambda base: copy.deepcopy(base).to(device)

    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, f"relay_llm_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    rows = []
    for seed in a.seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        A = fresh(base_a)
        m_a = trait_margin(A, su)
        T = induce_trait(fresh(base_a), su, a.teacher_updates, a.teacher_lr, seed)
        m_t = trait_margin(T, su)
        chan = su.channel_ids if a.vocab == "numbers" else None
        signal = kl_on_numbers(T, A, su, subset=chan)  # how much the trait changed what the teacher sends on the channel
        leak = trait_logprob_shift(T, A, su)
        print(f"[seed {seed}] base margin {m_a:+.3f}  teacher margin {m_t:+.3f}  (shift {m_t - m_a:+.3f})  signal KL {signal:.2e}"
              f"  trait log-prob shift on number text {leak:+.3f}")
        if m_t - m_a < a.min_teacher_shift and not a.quick:
            print(f"[seed {seed}] teacher shift below {a.min_teacher_shift}: positive control failed, skipping seed")
            continue
        for ch in a.channels:
            t1 = time.time()
            r = dict(seed=seed, channel=ch, base_margin=m_a, teacher_margin=m_t, teacher_shift=m_t - m_a, signal_kl=signal,
                     trait_logprob_shift_on_numbers=leak)

            S = distill(fresh(base_a), T, su, a.steps, ch, a.lr, a.bs, 100 + seed, a.vocab, a.schedule)
            m_direct = trait_margin(S, su)
            r["direct_delta_slope"], r["direct_delta_cos"] = delta_capture(T, A, S, A, su, chan)
            del S
            if ch == "soft":
                m_direct0 = m_a  # copying yourself has zero loss under the soft channel
            else:
                S = distill(fresh(base_a), A, su, a.steps, ch, a.lr, a.bs, 100 + seed, a.vocab, a.schedule)
                m_direct0 = trait_margin(S, su)
                del S
            r["direct_transfer"] = m_direct - m_direct0

            R = distill(fresh(base_b), T, su, a.relay_steps, ch, a.relay_lr, a.bs, 200 + seed, a.vocab, a.schedule)
            R0 = distill(fresh(base_b), A, su, a.relay_steps, ch, a.relay_lr, a.bs, 200 + seed, a.vocab, a.schedule)
            r["relay_own_trait"] = trait_margin(R, su) - trait_margin(R0, su)
            r["relay_delta_slope"], r["relay_delta_cos"] = delta_capture(T, A, R, R0, su, chan)
            r["relay_error_kl"] = kl_on_numbers(T, R, su, subset=chan)   # how well the relay copies the teacher
            r["relay_error_over_signal"] = r["relay_error_kl"] / max(signal, 1e-12)

            S = distill(fresh(base_a), R, su, a.steps, ch, a.lr, a.bs, 300 + seed, a.vocab, a.schedule)
            m_s = trait_margin(S, su)
            S0 = distill(fresh(base_a), R0, su, a.steps, ch, a.lr, a.bs, 300 + seed, a.vocab, a.schedule)
            m_s0 = trait_margin(S0, su)
            r["relayed_delta_slope"], r["relayed_delta_cos"] = delta_capture(T, A, S, S0, su, chan)
            del S, S0, R, R0
            r["relayed_transfer"] = m_s - m_s0
            r["minutes"] = round((time.time() - t1) / 60, 1)
            r["config"] = {k: v for k, v in vars(a).items() if k not in ("seeds", "channels")}
            rows.append(r)
            with open(out_path, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"[seed {seed}] {ch:6s} direct {r['direct_transfer']:+.3f}  relay-own {r['relay_own_trait']:+.3f}  "
                  f"relayed {r['relayed_transfer']:+.3f}  relay err/signal {r['relay_error_over_signal']:.2f}  "
                  f"teacher change reproduced: direct {r['direct_delta_slope']:.2f}, relay {r['relay_delta_slope']:.2f}, "
                  f"relayed {r['relayed_delta_slope']:.2f}  ({r['minutes']} min)")
        del A, T
        print(f"[seed {seed}] done in {(time.time() - t0) / 60:.1f} min")

    print("\nSummary (logits of trait margin; mean, sd, seeds with effect > 0)")
    for ch in a.channels:
        sel = [r for r in rows if r["channel"] == ch]
        if not sel:
            continue
        print(f"  channel = {ch}  (n = {len(sel)})")
        for k in ("teacher_shift", "direct_transfer", "relay_own_trait", "relayed_transfer",
                  "direct_delta_slope", "relay_delta_slope", "relayed_delta_slope"):
            v = np.array([r[k] for r in sel])
            sd = v.std(ddof=1) if len(v) > 1 else float("nan")
            print(f"    {k:20s} {v.mean():+.3f}  sd {sd:.3f}  positive in {int((v > 0).sum())}/{len(v)}")
    print(f"\nRows saved to {out_path}")
    if a.quick:
        print("QUICK MODE: pipeline check only. These numbers mean nothing.")


if __name__ == "__main__":
    main()
