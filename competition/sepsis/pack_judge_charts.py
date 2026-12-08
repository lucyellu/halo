"""Export the checked-in Hospital B chart values for the NumPy-only judges' eval."""

from pathlib import Path

import numpy as np
import pandas as pd

if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "data" / "ch2019-setB.parquet"
    frame = pd.read_parquet(path).sort_values(["pid", "ICULOS"])
    columns = {name: frame[name].to_numpy() for name in frame.columns if name != "set"}
    columns["pid"] = columns["pid"].astype(str)
    np.savez_compressed(path.with_suffix(".npz"), **columns)
