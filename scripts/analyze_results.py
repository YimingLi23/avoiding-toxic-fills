import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv("results/experiment_results.csv")

print("=== SUMMARY TABLE (mean ± SE, mean |inv|) ===\n")
regime_order = ["low", "medium", "high"]
strategy_order = ["Baseline", "InventoryAware", "InformationAware"]

for regime in regime_order:
    print(f"--- {regime} regime ---")
    print(f"{'Strategy':<20} {'Mean P&L':>12}  {'Mean |Inv|':>10}")
    print("-" * 48)
    sub = df[df["regime"] == regime]
    for strategy in strategy_order:
        rows = sub[sub["strategy"] == strategy]["pnl"]
        inv  = sub[sub["strategy"] == strategy]["inventory"].abs()
        n    = len(rows)
        se   = rows.std() / np.sqrt(n)
        print(f"{strategy:<20} ${rows.mean():>+7.2f} ±{se:5.2f}   {inv.mean():>8.1f}")
    print()

print("\n=== PAIRED T-TEST: InformationAware vs InventoryAware ===")
print("(same seed, same regime — controls for market path)\n")
print(f"{'Regime':<10} {'IA mean':>10} {'Inv mean':>10} {'Diff':>8} {'t-stat':>8} {'p-value':>10}")
print("-" * 60)

for regime in regime_order:
    sub = df[df["regime"] == regime]
    ia  = sub[sub["strategy"] == "InformationAware"].sort_values("seed")["pnl"].values
    inv = sub[sub["strategy"] == "InventoryAware"].sort_values("seed")["pnl"].values
    diff = ia - inv
    t, p = stats.ttest_rel(ia, inv)
    sig = "**" if p < 0.05 else ("*" if p < 0.10 else "")
    print(f"{regime:<10} ${ia.mean():>+7.2f}   ${inv.mean():>+7.2f}   "
          f"${diff.mean():>+5.2f}   {t:>7.3f}   {p:>9.4f} {sig}")