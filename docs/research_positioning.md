# Research positioning

## Relation to the field

This prototype sits at the intersection of **applied machine learning** and
**financial-risk analytics**, specifically the sub-area of *fraud detection on
evolving data streams*. Two long-standing challenges in this area are addressed
together rather than in isolation:

1. **Extreme class imbalance.** Fraud is a tiny fraction of transactions, so
   the choice of model objective and, especially, the choice of evaluation
   metric (precision-recall rather than accuracy or raw ROC) is itself a
   research-relevant decision.
2. **Concept drift.** Because fraud is adversarial, the data distribution is
   non-stationary; static models silently decay. Detecting drift and adapting
   to it is an active research topic in stream mining.

The prototype frames a single, sharply defined question — how much does a
static detector degrade under known drift, and can a lightweight adaptive
ensemble recover the loss while flagging when drift occurs — and answers it
with a controlled, reproducible experiment.

## Practical relevance

Fraud teams operate under a hard constraint: analysts can only review a small
number of flagged transactions per day. Two contributions of this prototype map
directly onto that reality:

- The **recall-at-alert-budget** metric measures performance in exactly the
  operating regime a real team faces, instead of an abstract average.
- The **drift detector** produces an actionable signal — *retrain now* — rather
  than letting performance silently decay until losses surface. Knowing *when*
  to retrain is itself valuable in production risk systems.

## How the prototype demonstrates technical implementation ability

The repository is structured to show the full arc from a research idea to a
reproducible artifact:

- **Problem formalization.** A streaming, prequential setup with explicit,
  leakage-safe train/evaluate separation.
- **Method design.** A classic sequential change detector (Page-Hinkley)
  integrated into a custom block-wise adaptive ensemble, with a documented
  cold-start guard and weight-reset-on-drift mechanism.
- **Sound evaluation.** Metrics chosen specifically for imbalance, plus
  windowed and latency diagnostics that probe behavior *around* drift rather
  than only in aggregate.
- **Reproducibility.** A single deterministic command regenerates the data,
  runs both methods, and emits metrics and figures; a test suite guards the
  pipeline.
- **Scientific honesty.** Modest, budget-dependent gains are reported as such,
  and limitations (synthetic data, abrupt drift, immediate labels,
  dataset-specific tuning) are stated plainly with concrete future work.

The emphasis throughout is on **translating a research idea into clean, modular,
runnable code** with defensible methodology — the core competency the prototype
is meant to evidence.
