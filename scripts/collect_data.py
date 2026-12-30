"""
Run 10 development simulations and save observations to data/raw/seed_{N}.csv
Seeds 0-9 are reserved for training data only.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from abides_core import abides
from configs.data_collection_config import build_config

DEV_SEEDS = range(10)  # seeds 0-9 for development/training

for seed in DEV_SEEDS:
    output_path = f"data/raw/seed_{seed}.csv"
    print(f"Running seed {seed}...")

    config = build_config(
        seed=seed,
        dc_output_path=output_path,
    )

    end_state = abides.run(config)

    # Find the data collection agent and save its records
    dc_agent = [
        a for a in end_state["agents"]
        if type(a).__name__ == "DataCollectionAgent"
    ][0]
    dc_agent.save()

print("Done. All seeds collected.")