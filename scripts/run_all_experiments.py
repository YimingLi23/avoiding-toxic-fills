import sys, os, csv
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import logging
logging.disable(logging.CRITICAL)   # silence INFO noise

from abides_core import abides
from configs.baseline_config         import build_config as baseline_cfg
from configs.inventory_aware_config  import build_config as inv_cfg
from configs.information_aware_config import build_config as info_cfg

# --- Experiment design ------------------------------------------------
REGIMES = {
    "low":    {"num_value_agents": 25},   # dev: sparse informed flow
    "medium": {"num_value_agents": 102},  # dev: current default
    "high":   {"num_value_agents": 250},  # HOLDOUT — run last
}

STRATEGIES = {
    "Baseline":         (baseline_cfg, "BaselineMarketMaker"),
    "InventoryAware":   (inv_cfg,      "InventoryAwareMarketMaker"),
    "InformationAware": (info_cfg,     "InformationAwareMarketMaker"),
}

DEV_SEEDS = list(range(10, 20))
HOLDOUT_SEEDS = list(range(20, 40))  # seeds 20–39 for high

# --- Run --------------------------------------------------------------
os.makedirs("results", exist_ok=True)
rows = []

for regime_name, regime_params in REGIMES.items():
    seeds = HOLDOUT_SEEDS if regime_name == "high" else DEV_SEEDS
    for strategy_name, (cfg_fn, agent_class) in STRATEGIES.items():
        print(f"\n[{regime_name:6s}] {strategy_name}")
        for seed in seeds:
            config = cfg_fn(seed=seed, **regime_params)
            end_state = abides.run(config)
            mm = next(a for a in end_state["agents"]
                      if type(a).__name__ == agent_class)

            cash     = mm.holdings.get("CASH", 0)
            inv      = mm.holdings.get("ABM",  0)
            mid      = getattr(mm, "last_mid", None) or 100_000
            net_pnl  = (cash + inv * mid - 10_000_000) / 100

            rows.append({
                "regime": regime_name, "strategy": strategy_name,
                "seed": seed, "pnl": net_pnl, "inventory": inv,
            })
            print(f"  seed {seed:2d}: P&L={net_pnl:+7.2f}  inv={inv:+5d}")

# --- Save + summarise -------------------------------------------------
df = pd.DataFrame(rows)
df.to_csv("results/experiment_results.csv", index=False)

print("\n\n=== SUMMARY BY REGIME × STRATEGY ===")
summary = (
    df.assign(abs_inv=df["inventory"].abs())
      .groupby(["regime", "strategy"])
      .agg(mean_pnl=("pnl","mean"), std_pnl=("pnl","std"),
           mean_inv=("abs_inv","mean"), n=("pnl","count"))
      .round(2)
)
# print in a readable order
for regime in ["low", "medium", "high"]:
    print(f"\n--- {regime} regime ---")
    print(summary.loc[regime].to_string())