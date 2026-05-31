from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

_PROJECT_ROOT = Path(__file__).resolve().parent
df = pd.read_csv(_PROJECT_ROOT / "energies-3058935-processed.csv")
y = df["avg_W"]
p = df["clear_sky"]

print(f"R2 of clear_sky: {r2_score(y, p):.4f}")
