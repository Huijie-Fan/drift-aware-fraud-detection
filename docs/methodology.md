# Methodology

This document describes the experimental design, the two methods compared, and
the rationale behind each modeling choice.

## 1. Problem formalization

We model a stream of transactions
`(x_t, y_t), t = 1, 2, ...` where `x_t ∈ R^d` is a transaction feature vector
and `y_t ∈ {0, 1}` indicates fraud. The positive class is extremely rare
(`P(y=1) ≈ 0.008`). The joint distribution `P_t(x, y)` is **non-stationary**:
at known time points the fraud-conditional distribution `P_t(x | y=1)` shifts.

The task is **prequential** (predict-then-update): at each step the model first
scores the incoming transaction, and only afterwards may it use the revealed
label to update itself. This ordering prevents the model from "seeing the
answer" before scoring, which is the realistic constraint in deployment.

## 2. Synthetic data with injected drift

Real fraud datasets cannot be redistributed and rarely expose a clean,
controllable drift signal. We therefore generate data so that **ground-truth
drift points are known**, enabling direct measurement of detection latency.

- Features come from class-conditional Gaussian mixtures: 3 legitimate blobs
  and 2 fraud blobs in `d`-dimensional space.
- An engineered `amount` feature is heavy-tailed (log-normal); fraud skews
  toward larger amounts, and that relationship itself strengthens across
  regimes.
- The stream is divided into `n_drifts + 1` equal regimes. At each boundary the
  fraud cluster centers shift by `drift_strength`; legitimate centers shift
  more mildly. This moves the **decision boundary**, not merely the class
  prior — the harder and more realistic form of drift.
- Everything is deterministic given a seed.

`data_generator.drift_points()` returns the exact injection indices used for
evaluation.

## 3. Preprocessing (leakage-safe)

In a stream we must never standardize past data using future statistics. The
`StreamScaler` fits a `StandardScaler` only on an initial warm-up window and
applies it forward. The `amount` feature is log-transformed (`log1p`) to
stabilize its heavy tail for both tree and linear learners.

## 4. Baseline: static classifier

A `HistGradientBoostingClassifier` (gradient-boosted trees) trained **once** on
the first `train_window` rows and then frozen. Two deliberate choices make it a
*fair, strong* baseline rather than a straw man:

- `class_weight="balanced"` so imbalance is handled at training time.
- Gradient boosting captures non-linear boundaries, so any gap versus the
  adaptive method is attributable to **non-adaptation**, not weak capacity.

## 5. Improved method: drift-aware adaptive ensemble

The stream is processed in fixed-size blocks. For each block:

1. **Test.** Score the block with the current weighted ensemble.
2. **Detect.** Feed the block's mean absolute error to a **Page-Hinkley**
   change detector. Page-Hinkley is a classic sequential test that accumulates
   the deviation of a signal from its running mean and fires when the
   cumulative deviation exceeds a threshold `λ`. It is `O(1)` per update and
   needs no held-out validation set.
3. **Train.** Fit a fresh shallow `DecisionTreeClassifier`
   (`class_weight="balanced"`) on the block and append it to a bounded pool.
4. **Adapt.** Decay existing learner weights multiplicatively each block. On
   **detected drift**, sharply down-weight all historical learners and reset
   the newest learner's weight to 1, so the post-drift block dominates and the
   ensemble recovers quickly.

### Why this design

- **Transparency over black-box online learning.** A bounded pool of
  block-trained trees with explicit weights is easy to inspect and reason
  about, which suits a research prototype whose goal is to *understand* drift
  response.
- **Imbalance handling is local.** Each learner uses balanced class weights, so
  rare fraud is not drowned out within a block.
- **Cold-start guard.** The first block is scored by an empty ensemble
  (constant 0.5); that block is excluded from the drift detector so it cannot
  corrupt the baseline error estimate.

### Hyperparameters

Defaults (`block_size=2000`, `max_learners=8`, `decay=0.85`, Page-Hinkley
`delta=0.0008`, `threshold=0.008`, `alpha=0.9`) were chosen so the detector
fires within roughly one block of each injected drift on the default stream
while producing no false alarms. They are exposed as constructor arguments and
CLI flags so the sensitivity can be explored. The detector threshold was set by
inspecting the block-error signal magnitude on the default stream; this tuning
is documented openly rather than hidden, and generalization to other streams is
an explicit limitation.

## 6. Evaluation

Accuracy is unusable under this imbalance. We report:

- **PR-AUC (average precision)** — primary metric; sensitive to the minority
  class.
- **ROC-AUC** — reported for comparison, with the caveat that it is optimistic
  under extreme imbalance.
- **Recall @ alert budget** — of the top `k%` highest-scoring transactions a
  human team could review, what fraction of fraud is caught? This mirrors real
  fraud-ops capacity constraints.
- **Windowed PR-AUC** — computed over sliding windows to visualize the
  drop-and-recovery pattern around drift.
- **Detection latency** — each detected drift is matched to the nearest
  following ground-truth point; we report mean latency, misses, and false
  alarms.

## 7. Fair comparison protocol

Both methods are evaluated on the **same post-training region** (`rows ≥
train_window`). The baseline trains on `[0:train_window]`; the adaptive model
begins streaming at the same index and builds its pool from there. This ensures
neither method is scored on rows it trained on, and both face identical drift
events.
