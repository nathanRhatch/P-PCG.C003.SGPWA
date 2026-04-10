"""
write_ghb_package.py - Extend GHB boundary heads for lower model
=================================================================
Extends the General Head Boundary package from 600 to 669 stress periods
using a regression between the reference monitoring well (003S004E20F003S)
and the calibrated GHB boundary heads.

Method:
  1. Extract calibrated GHB head time series (600 SPs)
  2. Load reference well (003S004E20F003S) observations through 2025
  3. Fit linear regression: ghb_head = slope * ref_head + intercept
     using the full calibrated period (R² = 0.946, n=600)
  4. Predict GHB heads for SP 601-669 from reference well observations
  5. Apply boundary smoothing to prevent discontinuity at SP 599/600

GHB structure:
  - 26 cells at column 288, rows 110-135, layer 1
  - Constant conductance = 53,292.767 m²/d
  - Head varies monthly per stress period

Usage:
    python src/write_ghb_package.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def extend_ghb(
    calibrated_ghb: Path = Path("models/calibration/2021 calibrated model/lower/GHB_ExpandedModified_Base.ghb"),
    obs_csv: Path = Path("observations/head/usgs_observed_head_raw.csv"),
    output_path: Path = Path("models/calibration/2021 extended model/lower/GHB_extended.ghb"),
    ref_well: str = "003S004E20F003S",
    nper: int = 669,
) -> Path:
    """
    Extend GHB package to nper stress periods.

    Parameters
    ----------
    calibrated_ghb : path to original GHB file (600 SPs)
    obs_csv : path to USGS observed head data
    output_path : where to write the extended GHB file
    ref_well : USGS well used for prediction (must have recent data)
    nper : target number of stress periods

    Returns
    -------
    Path to written file
    """
    calibrated_ghb = Path(calibrated_ghb)
    output_path = Path(output_path)

    # ---- 1. Parse calibrated GHB heads ----
    with open(calibrated_ghb) as f:
        lines = f.readlines()

    cal_heads = []
    current_sp = 0
    cond = None
    cells = []

    for line in lines:
        if "****" in line and "SP" in line:
            current_sp += 1
        parts = line.strip().split()
        if len(parts) == 5 and current_sp > 0:
            try:
                lay, row, col = int(parts[0]), int(parts[1]), int(parts[2])
                head, c = float(parts[3]), float(parts[4])
                if len(cal_heads) < current_sp:
                    cal_heads.append(head)
                if cond is None:
                    cond = c
                if (lay, row, col) not in cells:
                    cells.append((lay, row, col))
            except ValueError:
                pass

    n_cal = len(cal_heads)
    print(f"Calibrated GHB: {n_cal} SPs, {len(cells)} cells, cond={cond:.3f}")

    # ---- 2. Load reference well ----
    obs = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs = obs.loc[obs.head_ft > -9000]
    ref = obs.loc[obs.targetname == ref_well].set_index("datetime")["head_ft"].sort_index()
    print(f"Reference well {ref_well}: {len(ref)} obs, {ref.index.min():%Y-%m} to {ref.index.max():%Y-%m}")

    # ---- 3. Resample reference well to monthly ----
    model_dates = pd.date_range("1970-01-01", periods=nper, freq="MS")
    ref_monthly = ref.resample("MS").mean()
    ref_all = ref_monthly.reindex(model_dates).interpolate(method="time", limit_direction="both")

    # ---- 4. Regression (calibrated period) ----
    cal_series = pd.Series(cal_heads, index=model_dates[:n_cal])
    merged = pd.DataFrame({"cal_ghb": cal_series, "ref": ref_all[:n_cal]}).dropna()
    slope, intercept = np.polyfit(merged["ref"], merged["cal_ghb"], 1)
    r2 = np.corrcoef(merged["ref"], merged["cal_ghb"])[0, 1] ** 2
    print(f"Regression: ghb = {slope:.4f} * ref + {intercept:.1f}  (R²={r2:.3f}, n={len(merged)})")

    # ---- 5. Build extended head series ----
    ghb_heads = np.zeros(nper)
    for i in range(n_cal):
        ghb_heads[i] = cal_heads[i]

    for i in range(n_cal, nper):
        if pd.notna(ref_all.iloc[i]):
            ghb_heads[i] = slope * ref_all.iloc[i] + intercept
        else:
            ghb_heads[i] = ghb_heads[i - 1]

    # Smooth boundary
    boundary_adj = ghb_heads[n_cal] - ghb_heads[n_cal - 1]
    if abs(boundary_adj) > 5:
        print(f"Boundary smoothing: {boundary_adj:.1f} ft adjustment")
        for i in range(n_cal, nper):
            ghb_heads[i] -= boundary_adj

    print(f"Extended range: {ghb_heads[n_cal:nper].min():.1f} to {ghb_heads[n_cal:nper].max():.1f} ft")

    # ---- 6. Write file ----
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(f"# GHB package, from 1/1/1970 to 9/1/2025: SP 1-{nper}\n")
        f.write(f"{len(cells)} 70\n")
        for sp in range(nper):
            dt = model_dates[sp]
            head = ghb_heads[sp]
            f.write(f"  {len(cells)}\t\t\t\t\t\t\t\t\t !! **** SP {sp+1} **** {dt.strftime('%b %Y')}\n")
            for lay, row, col in cells:
                f.write(f"  {lay}  {row}  {col}  {head:.1f}  {cond:.3f}\n")

    print(f"Written: {output_path} ({nper} SPs)")
    return output_path


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    extend_ghb()
