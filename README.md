# drift-aware-fraud-detection

A research prototype for **detecting and adapting to temporal concept drift in
highly imbalanced credit-card fraud streams**. It compares a static baseline
classifier against a drift-aware adaptive ensemble on a controllable synthetic
transaction stream, using evaluation metrics appropriate for extreme class
imbalance.

---

## Project overview

Deployed fraud-detection models are usually trained once and then frozen. But
fraud is adversarial: attackers change tactics, and the legitimate-vs-fraud
decision boundary moves over time. This phenomenon, **concept drift**, silently
degrades static models. This prototype studies one narrow version of that
problem and demonstrates a lightweight, transparent mechanism to detect drift
and recover from it.

## Research problem

> In a streaming credit-card transaction setting where fraud is <1% of all
> transactions, how much does a static classifier degrade as the fraud
> distribution drifts, and can a lightweight drift-aware adaptive ensemble
> recover lost detection performance while flagging *when* drift occurs?

The scope is deliberately narrow: a single, well-defined streaming task with
**injected drift at known time points**, so that detection latency and recovery
can be measured directly rather than guessed at.

## Why this topic matters

Concept drift under class imbalance is a recognized open challenge in fraud
analytics. Two pressures collide: the minority class makes naive metrics
useless (a model that never predicts fraud is >99% "accurate"), and drift makes
yesterday's decision boundary wrong today. Methods that handle both at once,
and that surface drift to a human analyst, are operationally valuable because
they tell a fraud team *when to retrain* instead of waiting for losses to
reveal the problem.

## Repository structure

```
drift-aware-fraud-detection/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # synthetic stream with injected drift
│   ├── preprocessing.py      # leakage-safe scaling & feature engineering
│   ├── baseline.py           # static train-once classifier
│   ├── model.py              # drift-aware adaptive ensemble + Page-Hinkley
│   ├── evaluation.py         # PR-AUC, recall@budget, windowed metrics
│   └── visualization.py      # plots for windowed performance & drift
├── experiments/
│   └── run_experiment.py     # reproducible end-to-end comparison
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

Requires Python 3.10+.

```bash
git clone <your-fork-url> drift-aware-fraud-detection
cd drift-aware-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full experiment (a few minutes on a laptop):

```bash
python experiments/run_experiment.py
```

This generates a 60,000-row synthetic stream with 2 injected drift events,
runs both methods, and writes artifacts to `results/`:

- `metrics.json` — headline metrics for both methods
- `drift_report.json` — drift-detection latency diagnostics
- `windowed_pr_auc.png` — performance vs. stream position with drift markers
- `pr_auc_bars.png` — summary bar chart

Run the tests:

```bash
python -m pytest tests/ -q
```

You can vary the experiment, e.g. stronger drift or a different alert budget:

```bash
python experiments/run_experiment.py --n-drifts 3 --drift-strength 2.5 --seed 7
```

## Methodology summary

1. **Synthetic stream.** Transactions are drawn from class-conditional Gaussian
   mixtures plus a heavy-tailed `amount` feature. Drift is injected by shifting
   the fraud (and, more mildly, the legitimate) cluster centers at fixed
   regime boundaries, so ground-truth drift points are known.
2. **Leakage-safe preprocessing.** The scaler is fit only on an initial warm-up
   window and applied forward, mirroring a deployed system.
3. **Baseline.** A `HistGradientBoostingClassifier` with balanced class weights,
   trained once on the initial window and frozen.
4. **Improved method.** A block-wise **adaptive ensemble** of shallow trees.
   Each block is scored (test), then a fresh learner is trained on it (train);
   learner weights decay over time. A **Page-Hinkley** detector monitors the
   per-block error signal and, on detected drift, sharply down-weights stale
   learners so the model recovers quickly.
5. **Evaluation.** PR-AUC (primary), ROC-AUC (comparison), recall at fixed alert
   budgets, and windowed PR-AUC to visualize drop-and-recovery around drift.
   Drift-detection latency is matched against the known injection points.

See [`docs/methodology.md`](docs/methodology.md) for details.

## Example output

A representative run (default settings, `seed=42`) produced:

| Metric            | Static baseline | Adaptive ensemble |
|-------------------|-----------------|-------------------|
| PR-AUC            | 0.908           | **0.918**         |
| ROC-AUC           | 0.998           | 0.993             |
| Recall @ 0.5%     | 0.579           | **0.627**         |
| Recall @ 1.0%     | 0.950           | 0.909             |
| Recall @ 2.0%     | 0.977           | 0.922             |

Drift detection (evaluated region): **2 of 2** injected drifts detected,
**0** missed, **0** false alarms, mean latency ≈ one block (~1,000 rows).

Interpretation: the adaptive method yields a modest PR-AUC gain and a clear
improvement in recall at the tightest alert budget (the regime fraud teams
care about most), while also surfacing *when* drift happened. Under a generous
alert budget the static model remains competitive — an honest result that the
methodology section discusses rather than hides. Exact numbers will vary with
seed and settings.

## Limitations

This is a prototype on synthetic data with idealized, abrupt drift. Real fraud
exhibits gradual and recurring drift, richer feature interactions, label delay,
and adversarial feedback loops not modeled here. See
[`docs/limitations.md`](docs/limitations.md) for the full discussion and
future-work directions.

## Future work

- Validate on a public dataset (e.g. the ULB credit-card fraud dataset) with a
  realistic temporal split.
- Model **delayed labels** (fraud is often confirmed days later).
- Add gradual and recurring drift regimes and compare against established
  online-learning baselines.
- Cost-sensitive evaluation using realistic per-transaction loss.

## Disclaimer

This is a **research prototype** intended to demonstrate a reproducible
research-to-implementation workflow. It is not production software, has not
been validated on real financial data, and must not be used to make real
fraud, credit, or financial decisions.

## License

MIT — see [LICENSE](LICENSE).
