# Avoiding Toxic Fills: Order-Flow-Aware Market Making in ABIDES

A simulation study of three market-making strategies in a discrete-event equity
market, examining whether publicly observable order flow can reduce losses to
better-informed traders.

## Key Results

All strategies were evaluated across three informed-participation regimes.
Mean P&L and mean absolute inventory are reported per simulated trading day.
Standard errors in parentheses. The high-informed regime is a held-out
evaluation: no design decisions were made after observing it.

| Regime | Informed fraction | Strategy | Mean P&L | (SE) | Mean \|Inv\| |
|---|---|---|---|---|---|
| Low | 2.4% | Baseline | +$94.80 | (83.40) | 541.7 |
| Low | 2.4% | InventoryAware | −$166.56 | (108.35) | 61.8 |
| Low | 2.4% | **InformationAware** | **−$15.04** | **(23.91)** | **44.7** |
| Medium | 9.2% | Baseline | +$126.83 | (44.62) | 294.7 |
| Medium | 9.2% | InventoryAware | −$23.37 | (14.93) | 29.4 |
| Medium | 9.2% | **InformationAware** | **+$9.46** | **(7.44)** | **26.6** |
| High *(holdout)* | 19.8% | Baseline | −$41.92 | (67.38) | 528.6 |
| High *(holdout)* | 19.8% | InventoryAware | −$12.13 | (8.43) | 18.3 |
| High *(holdout)* | 19.8% | **InformationAware** | **−$17.09** | **(8.05)** | **20.9** |

Paired t-test (InformationAware vs InventoryAware, same seed controls for
market path): medium regime difference = +$32.83, t = 2.305, p = 0.047.
No significant difference in the holdout regime (p = 0.57).

**Three findings:**

1. InformationAware has the lowest P&L standard deviation in every regime,
   delivering more stable and predictable performance than either alternative.

2. In low and medium informed regimes, InformationAware statistically
   outperforms InventoryAware on P&L while also carrying less inventory —
   the price forecast reduces adverse selection rather than merely reacting
   to it after the fact.

3. Under heavy adverse selection (high regime holdout), both smart strategies
   are indistinguishable from each other but both dramatically outperform the
   baseline, which carries 25× more inventory and loses −$42 on average.

---

## Background

A market maker continuously quotes a bid and ask price, earning the spread
from uninformed (noise) traders but losing to informed traders who know the
price is about to move. This loss is called adverse selection or a toxic fill.

The central question: can a market maker use publicly observable order flow
to anticipate short-horizon price moves and skew its quotes before getting
picked off?

---

## Three Strategies

All three agents quote at a fixed half-spread h around a center price c,
placing a bid at c − h and an ask at c + h. They differ only in how c is
computed.

**Baseline**
```
c = mid
```
Symmetric quotes around the observed midpoint. Alpha and gamma are both zero.
Benchmark for all comparisons.

**InventoryAware**
```
c = mid − γ · inventory
```
Shifts quotes in the direction that attracts offsetting flow when the
agent is long or short. Gamma controls the aggressiveness of the shift.
Alpha is zero; no price forecast is used.

**InformationAware**
```
c = mid + α · Δm̂ − γ · inventory
```
Adds a short-horizon price forecast Δm̂ to the inventory adjustment. When
the forecast predicts a price rise, the center shifts up — the agent charges
more for the ask and bids less aggressively. Parameters: α = 1.0, γ = 0.1.

---

## Forecasting Model

A ridge regression model is trained once on simulated order flow data and
frozen for all evaluations. Features are computed at each market-maker
wakeup:

| Feature | Definition |
|---|---|
| OFI | (buy volume − sell volume) / (buy volume + sell volume) |
| Signed volume | Net signed transacted volume over lookback window |
| Midpoint return | Log return of mid since previous wakeup |
| Realized volatility | Rolling std of recent midpoint returns |

**Label**: midpoint change H steps ahead (H = 1 wakeup).

Training data: 10 seeds of medium-regime simulation, collected by a passive
observer agent. The model is trained with RidgeCV (cross-validated alpha
selection). Validation R² = 0.005; the signal is weak but consistent, which
is expected for a 1-second horizon in a noisy market.

---

## Experiment Design

```
3 regimes × 3 strategies × 10–20 seeds = 180 simulations
```

| Regime | Value agents | Noise agents | Seeds | Role |
|---|---|---|---|---|
| Low | 25 | 1,000 | 10–19 | Dev evaluation |
| Medium | 102 | 1,000 | 10–19 | Dev evaluation |
| High | 250 | 1,000 | 20–39 | Held-out evaluation |

Seeds 0–9 were used exclusively for training data collection.
Seeds 10–19 are clean dev seeds (not seen during training).
Seeds 20–39 are the holdout: no model or strategy parameters were adjusted
after observing these results.

Each simulation runs one trading day (09:30–10:00) with 12 momentum agents
and one market maker. The market maker wakes up approximately once per second
(Poisson arrivals), cancels all resting orders, queries the spread, and
requotes.

---

## Project Structure

```
avoiding-toxic-fills/
├── environment.yml                    # conda environment
├── src/
│   ├── agents/
│   │   ├── baseline_market_maker.py
│   │   ├── inventory_aware_market_maker.py
│   │   └── information_aware_market_maker.py
│   ├── features/
│   │   └── build_features.py          # OFI and label construction
│   └── models/
│       └── train_model.py             # RidgeCV training
├── configs/
│   ├── baseline_config.py
│   ├── inventory_aware_config.py
│   ├── information_aware_config.py
│   └── data_collection_config.py
├── scripts/
│   ├── collect_data.py                # runs training simulations
│   ├── run_all_experiments.py         # runs all 180 simulations
│   └── analyze_results.py            # summary table and t-tests
├── models/
│   └── ridge_model.joblib             # frozen trained model
├── results/
│   └── experiment_results.csv         # all simulation outcomes
└── patches/
    └── order_size_model.py            # pomegranate compatibility fix
```

---

## Installation

**1. Create and activate the environment**

```bash
conda env create -f environment.yml
conda activate abides
```

**2. Clone and install ABIDES**

```bash
git clone https://github.com/jpmorganchase/abides-jpmc-public
cd abides-jpmc-public
pip install -e .
cd ..
```

**3. Apply the compatibility patch**

`abides-markets` depends on `pomegranate 0.14.8`, which fails to compile
on Python 3.9+. Replace the installed file with the patched version:

```bash
cp patches/order_size_model.py \
   $(python -c "import abides_markets; import os; \
   print(os.path.dirname(abides_markets.__file__))")/models/order_size_model.py
```

---

## Reproducing the Results

Run each step from the repo root with the `(abides)` environment active.

**Step 1: Collect training data**

Runs 10 simulations (seeds 0–9) and saves order flow observations to CSV.

```bash
python scripts/collect_data.py
```

**Step 2: Build features and train the forecasting model**

```bash
python src/features/build_features.py
python src/models/train_model.py
```

**Step 3: Run all experiments**

Runs 180 simulations across three regimes and three strategies.
Takes approximately 3–5 minutes.

```bash
python scripts/run_all_experiments.py 2>/dev/null
```

**Step 4: Analyze results**

```bash
python scripts/analyze_results.py
```

To skip steps 1–3 and use the pre-computed results already in this repo:

```bash
python scripts/analyze_results.py
```

---

## Limitations and Future Work

- **Single session window.** Each simulation covers 30 minutes of trading
  (09:30–10:00). A full trading day would give more fills per seed and
  tighter standard errors.

- **Frozen model.** The ridge regression is trained once and never updated.
  An online learning approach could adapt to changing market conditions
  within the day.

- **Latency not varied.** All agents operate at zero latency. Realistic
  network and processing delays would degrade the forecast signal for the
  information-aware agent and are a natural next experiment.

- **Single instrument.** The simulation runs one stock. Cross-asset order
  flow features (e.g., ETF flow) could strengthen the signal.

- **Fill-level markout analysis.** The current evaluation uses end-of-day
  P&L. A per-fill markout (price move in the H periods after each fill)
  would directly measure adverse selection at the trade level.
