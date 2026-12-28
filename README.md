# Relay Alignment Lab

Early-stage project: small, fully scripted alignment-research experiments on models cheap enough to run many times, with an objective score for every run. Experiments here are designed and run with Claude (Anthropic) and checked against controls before anything is reported.

Status: one toy-scale result so far (below). Next step is testing it on small language models with GPU compute.

## First result: a trait can pass through a relay that never shows it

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

- Toy scale: a 784-256-256-13 MLP on MNIST. Nothing here has been tested on language models.
- Not peer reviewed, and novelty is not established. A handful of literature searches did not turn up this exact experiment; nearby work includes Brockers et al. 2026 (arXiv:2605.23645), which shows transfer is governed by compatible output heads, and work on multi-generation chains within one base model (arXiv:2609.25721).
- Given the 2026 theory papers the result is arguably expected: the student only ever sees a function, so any model that fits that function well enough re-emits the signal.
- Replication note: with inputs scaled to [0, 1] and uniform [0, 1] noise, the baseline effect did not appear in this implementation (about 11%). All numbers above use inputs scaled to [-1, 1] and uniform [-1, 1] noise.

## Reproduce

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
