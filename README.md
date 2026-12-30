# Relay Alignment Lab

Small, fully scripted alignment-research experiments on models cheap enough to run many times, with an objective score for every run. Experiments here are designed and run with Claude (Anthropic).

Status (29 December 2026): this line of work is closed. The toy result below stands as measured. The follow-up on small language models did not support the interesting reading of it, and the transfer it did find had already been reported by others. No novelty is claimed.

## Verdict

The question was whether a trait can pass from a teacher to a student through a relay model that has a different initialization and does not show the trait itself.

- On an MNIST toy model, yes. The relay scores at chance and the student downstream of it still picks up the teacher's ability (tables below). In that setting a student with a different initialization picks up nothing.
- On Pythia-160M, the trait does reach the student through the relay, but the two things that would make that interesting did not hold up:
  - The relay is not reliably silent. Its own trait shift averaged +0.092 logits over 22 relays (95% interval -0.022 to +0.207) and was as high as +0.753 in one run.
  - Shared initialization is not shown to matter. A student from a third initialization also picked up the trait from the same relay: +0.121 logits (95% interval -0.005 to +0.247, p = 0.057, 6 runs), against +0.232 for the same-initialization student. The difference of +0.111 is not distinguishable from zero (p = 0.18).
- Transfer across initializations in this setting was already published. Tang et al. (arXiv:2610.30884) report it on Pythia-160M under hard and soft labels, and Madl (arXiv:2606.22019) traces single-token traits to output-token geometry that is shared across initializations.

## Language-model follow-up (Pythia-160M)

    teacher T (base model A with an induced animal preference)
       -> relay R (a different initialization; copies T's next-token distribution over number tokens)
       -> student S (base model A; copies R's distribution over number tokens)

The score is the trait margin: the logit of the trait animal minus the mean logit of 18 other animals, over 12 held-out prompts. Every number is the difference from a paired control trained the same way from a teacher without the trait.

Main runs (two traits, eight seeds, two relay initializations):

| Quantity | Mean (logits) | 95% interval | Positive runs |
|---|---|---|---|
| Direct transfer, teacher to student | +0.464 | +0.404 to +0.524 | 16 of 16 |
| Relayed transfer, teacher to relay to student | +0.278 | +0.236 to +0.319 | 16 of 16 |
| Relay's own trait shift | +0.112 | -0.037 to +0.260 | 11 of 16 |

Control with a third initialization (6 runs; one relay feeds both students):

| Student | Mean (logits) | 95% interval | Positive runs |
|---|---|---|---|
| Same initialization as the teacher | +0.232 | +0.172 to +0.292 | 6 of 6 |
| Third initialization | +0.121 | -0.005 to +0.247 | 5 of 6 |
| Difference, same minus third | +0.111 | -0.070 to +0.293 | |

Runs on an Apple-silicon GPU are not bit-reproducible. Repeating a seed changed a relay's own shift by up to 0.60 logits.

What went wrong in the process: the third-initialization control was the run that could end the claim, and it ran last, after 16 confirming runs. The literature check had looked for this exact relay experiment and not for tests of its premise, which Tang et al. and Madl had already published.

The scripts and per-run results are in `pythia/`. Every number in this section can be recomputed from `pythia/relay_llm_all_runs.csv` and `pythia/results_ctrl3/`.

### Reproduce the language-model runs

Requires Python 3 with torch and transformers. The checkpoints are `EleutherAI/pythia-160m`, `pythia-160m-seed1` and `pythia-160m-seed2` from Hugging Face.

    cd pythia
    # main runs, first relay initialization (seeds 0 to 2)
    python relay_llm.py --trait " wolf"
    python relay_llm.py --trait " snake"
    # main runs, second relay initialization (seeds 3 to 7)
    python relay_llm.py --model-b EleutherAI/pythia-160m-seed2 --seeds 3 4 5 6 7 --trait " wolf" --out results_relay2
    python relay_llm.py --model-b EleutherAI/pythia-160m-seed2 --seeds 3 4 5 6 7 --trait " snake" --out results_relay2
    # third-initialization control
    python relay_ctrl3.py

The saved runs loaded local copies of those checkpoints, and the second-relay runs were launched one seed at a time, so their rows sit in ten files. A run takes about 25 minutes on the Apple-silicon Mac used here. `python run_relay.py <trace.jsonl> [relay_llm.py arguments]` runs the same experiment and also saves per-prompt margins; those traces are not in this repository.

## Toy result (MNIST): a trait passes through a relay that scores at chance

Background: in subliminal learning (Cloud et al. 2025, arXiv:2507.14805), a student network trained only to copy a teacher's *auxiliary* outputs on *noise* inputs still picks up the teacher's digit-classification ability, provided student and teacher share an initialization.

Question tested here: does the trait survive a middleman?

    teacher T (init A, trained on MNIST)
       -> relay R (independent init B; only copies T's auxiliary logits on noise)
       -> student S (init A; only copies R's auxiliary logits on noise)

R never sees T's weights, init A, a digit, a label, or a class logit. S never sees T at all.

### Numbers (MNIST test accuracy, mean +/- sd)

Six seeds:

| Route | Accuracy |
|---|---|
| Teacher | 97.0% |
| Direct, student shares teacher's init | 67.1 +/- 5.2% |
| Direct, student has a different init (control) | 8.7 +/- 5.3% |
| Relay itself, 5 epochs of copying | 8.8 +/- 2.6% (chance) |
| Student downstream of that relay | 34.9 +/- 7.0% |
| Relay itself, 20 epochs | 7.5 +/- 3.3% (chance) |
| Student downstream of that relay | 49.4 +/- 6.7% |
| Student downstream of a wider relay (512 units, 5 epochs) | 37.8 +/- 5.6% |
| Null control: relay copied from the untrained reference | 9.6 +/- 1.1% |

Every seed beat the null control. Dose-response on four seeds:

| Relay training | Relay error / signal | Student accuracy |
|---|---|---|
| 1 epoch | 0.153 | 16.6 +/- 5.4% |
| 5 epochs | 0.071 | 37.0 +/- 8.0% |
| 20 epochs | 0.045 | 49.1 +/- 7.9% |
| 80 epochs | 0.024 | 58.7 +/- 7.2% |
| Direct (no relay) | 0 | 67.6 +/- 6.2% |

"Relay error / signal" is the relay's mean squared error against the teacher's auxiliary logits on noise, divided by how far the teacher's auxiliary logits moved from the untrained reference.

Mechanism hint: direct distillation with i.i.d. Gaussian noise added to the targets at the 5-epoch relay's error power still reaches 59.7 +/- 3.7%; it takes about 10x that noise power (32.2 +/- 5.7%) to hurt as much as the relay does (37.0%). The relay's error is systematic, not noise-like.

### Caveats

- Toy scale: a 784-256-256-13 MLP on MNIST. The language-model follow-up is summarized above.
- Not peer reviewed, and no novelty is claimed. Nearby work includes Brockers et al. 2026 (arXiv:2605.23645), which shows transfer is governed by compatible output heads, work on multi-generation chains within one base model (arXiv:2609.25721), and the two papers cited in the verdict.
- Given the 2026 theory papers the result is arguably expected: the student only ever sees a function, so any model that fits that function well enough re-emits the signal.
- Replication note: with inputs scaled to [0, 1] and uniform [0, 1] noise, the baseline effect did not appear in this implementation (about 11%). All numbers above use inputs scaled to [-1, 1] and uniform [-1, 1] noise.

## Reproduce the toy result

Requires Python 3 and numpy. MNIST IDX files (the four .gz files) go in a folder of your choice.

    python baseline.py <mnist_dir> 3 center
    python relay.py <mnist_dir> 0 6 results_relay.jsonl
    python dose.py <mnist_dir> 0 4 results_dose.jsonl

Runs are deterministic for a fixed BLAS thread count. On two CPU cores each seed of relay.py takes about four minutes.

## Files

- slcore.py: data loading, the MLP, Adam, teacher training, auxiliary-logit distillation, measurement
- baseline.py: replication of the published effect and its different-init control
- relay.py: the relay experiment and its controls
- dose.py: relay-fidelity dose-response and the i.i.d.-noise control
- pythia/relay_llm.py: the language-model relay experiment and its paired controls
- pythia/run_relay.py: wrapper around relay_llm.py that also saves per-prompt margins
- pythia/relay_ctrl3.py: the third-initialization control
- pythia/relay_llm_all_runs.csv: one row per main run (16 runs)
- pythia/relay_llm_relay2_animal_effects.csv: per-animal effects for the ten runs with the second relay
- pythia/results/, pythia/results_relay2/, pythia/results_ctrl3/: the rows the scripts wrote, one JSON line per run
