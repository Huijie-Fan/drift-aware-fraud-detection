# Limitations and future work

This prototype is intentionally narrow. Being explicit about what it does *not*
establish is part of doing the research honestly.

## Limitations

### Data is synthetic and idealized
The stream is generated from Gaussian mixtures with **abrupt** drift at known
points. Real fraud data has correlated, non-Gaussian features, gradual and
recurring drift, seasonality, and entity-level structure (cards, merchants)
that this generator does not capture. Results here should be read as a
controlled study of mechanism, not as evidence of real-world performance.

### Drift is abrupt and labeled at known points
We inject drift at fixed boundaries and know exactly where they are. This makes
detection latency measurable but is easier than reality, where drift is often
gradual, partial, or recurring, and where no ground-truth drift labels exist.

### Labels are assumed immediate
The prequential setup reveals the true label right after scoring. In practice,
fraud labels are **delayed** (chargebacks and investigations take days to
weeks), which materially changes what an adaptive system can learn and when.

### Detector tuning is dataset-specific
The Page-Hinkley threshold was set by inspecting the block-error magnitude on
the default stream. It detects both injected drifts cleanly here, but the same
values are not guaranteed to transfer to other streams or to real data without
re-tuning. A principled, self-calibrating threshold is future work.

### Gains are modest and budget-dependent
The adaptive method improves PR-AUC slightly and improves recall at the
tightest alert budget, but the static baseline remains competitive — and
sometimes better — at looser budgets. We report this rather than cherry-picking
a single favorable metric. The honest takeaway is that adaptation helps most in
the operating regime with the scarcest analyst attention, and that it adds the
distinct benefit of *flagging when drift occurs*.

### No cost-sensitive evaluation
All fraud is treated as equally costly. Real systems weigh transaction value
and the asymmetric cost of false negatives versus false positives.

### Single estimator family
The baseline uses gradient boosting and the adaptive ensemble uses shallow
trees. We do not isolate "adaptation" from "ensemble of trees vs. one boosted
model" with a fully matched ablation; a same-base-learner comparison would
sharpen the causal claim.

## Future work

1. **Public-dataset validation.** Reproduce the study on the ULB credit-card
   fraud dataset with a realistic temporal split and report whether the
   adaptive gains hold.
2. **Delayed-label modeling.** Introduce a configurable label-delay so the
   adaptive method can only learn from labels old enough to be confirmed.
3. **Richer drift.** Add gradual, incremental, and recurring drift regimes;
   compare against established online learners (e.g. Hoeffding trees, ADWIN-
   bagging) using a standard streaming framework.
4. **Self-calibrating detection.** Replace the hand-set Page-Hinkley threshold
   with an adaptive threshold derived from the warm-up error distribution.
5. **Matched ablation.** Hold the base learner fixed across both methods to
   isolate the contribution of adaptation from the contribution of ensembling.
6. **Cost-sensitive metrics.** Evaluate with per-transaction monetary cost and
   an alert-capacity constraint to reflect real fraud-ops economics.
