import sys
sys.path.insert(0, '.')

import numpy as np
from abides_core import abides
from configs.baseline_config import build_config as baseline_cfg
from configs.inventory_aware_config import build_config as inv_cfg
from configs.information_aware_config import build_config as info_cfg

SEEDS = list(range(10))

configs = {
    "Baseline":          (baseline_cfg, "BaselineMarketMaker"),
    "InventoryAware":    (inv_cfg,      "InventoryAwareMarketMaker"),
    "InformationAware":  (info_cfg,     "InformationAwareMarketMaker"),
}

results = {}

for name, (cfg_fn, agent_class) in configs.items():
    pnls = []
    inventories = []
    print(f"\nRunning {name}...")
    for seed in SEEDS:
        config = cfg_fn(seed=seed)
        end_state = abides.run(config)
        mm = [a for a in end_state["agents"] if type(a).__name__ == agent_class][0]
        # Net P&L: ending cash + mark-to-market holdings - starting cash
        # ABIDES reports mean ending value directly; extract from holdings
        holdings = mm.holdings.get("ABM", 0)
        cash = mm.holdings.get("CASH", 0)
        # get last known mid from exchange for mark-to-market
        exchange = [a for a in end_state["agents"] if hasattr(a, "order_books")][0]
        book = exchange.order_books["ABM"]
        # Get end-of-day mid price
        exchange = [a for a in end_state["agents"] if hasattr(a, "order_books")][0]
        book = exchange.order_books["ABM"]

        def get_price(level):
            if hasattr(level, "limit_price"):
                return level.limit_price
            elif isinstance(level, (list, tuple)):
                return level[0]
            return None

        best_bid = get_price(book.bids[0]) if book.bids else None
        best_ask = get_price(book.asks[0]) if book.asks else None

        if best_bid and best_ask:
            mid = int((best_bid + best_ask) / 2)
        else:
            # Book empty at close — use agent's last known mid, or $1000 fallback
            mid = getattr(mm, "last_mid", None) or 100_000
        
        net_pnl = (cash + holdings * mid - 10_000_000) / 100  # cents → dollars
        pnls.append(net_pnl)
        inventories.append(abs(holdings))
        print(f"  seed {seed:2d}: P&L=${net_pnl:+.2f}, |inv|={abs(holdings)}")
    results[name] = {"pnl": pnls, "inv": inventories}

print("\n\n=== SUMMARY (10 seeds) ===")
print(f"{'Strategy':<20} {'Mean P&L':>10} {'Std P&L':>10} {'Mean |Inv|':>12}")
print("-" * 55)
for name, r in results.items():
    print(f"{name:<20} {np.mean(r['pnl']):>+10.2f} {np.std(r['pnl']):>10.2f} {np.mean(r['inv']):>12.1f}")