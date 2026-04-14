"""
pest_observations.py - Observation extraction for PEST++IES history matching
=============================================================================
Extracts four observation groups from simulated and observed head data:

  1. simhead       (35% phi) - Direct head observations at monitoring wells
  2. head_trend    (20% phi) - Annual head change (dh/dt) at each well
  3. rolling_avg   (20% phi) - Rolling average heads (12/36/60 month windows)
  4. lateral_diff  (25% phi) - Head differences between well pairs

All functions take a workspace path and write CSV files that PstFrom
can register as observations. Corresponding observed values are computed
from USGS monitoring well data.

Usage (called by forward_run.py during PEST):
    extract_sim_heads(ws='.')
    extract_head_trends(ws='.')
    extract_rolling_avg_heads(ws='.')
    extract_lateral_diffs(ws='.')
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import os

import flopy


# ============================================================
# Constants
# ============================================================
M_TO_FT = 1.0 / 0.3048
AF_TO_M3 = 1233.48184


# ============================================================
# sim_head.csv creation (called by forward_run.py)
# ============================================================

def create_sim_head_csv(
    ws: str = ".",
    hds_file: str = "l_lower.hds",
    lookup_csv: str = "head_lookup_rowcol.csv",
    model_start: str = "1970-01-01",
    output_file: str = "sim_head.csv",
) -> pd.DataFrame:
    """
    Read the lower-model .hds binary and extract simulated heads at
    observation well locations.  Writes sim_head.csv into the workspace.

    Parameters
    ----------
    ws : workspace directory (default "." for PEST runs)
    hds_file : name of the .hds file *relative to ws*
    lookup_csv : path to the well lookup CSV (targetname, row, col).
                 Can be absolute or relative to ws.
    model_start : ISO date string for stress period 0
    output_file : name of the output CSV *relative to ws*

    Returns
    -------
    DataFrame indexed by datetime with columns "{wellname}_Lay{n}"
    """
    # ws = Path(ws)
    hds_path = os.path.join(ws , hds_file)
    out_path = os.path.join(ws , output_file)

    # lookup_csv may be absolute (during setup) or relative to ws
    if not os.path.isabs(lookup_csv):
        lookup_csv = os.path.join(ws, lookup_csv)
    lookup = pd.read_csv(lookup_csv)

    hf = flopy.utils.HeadFile(str(hds_path))
    kstpkper = hf.get_kstpkper()
    nlay = hf.get_data(kstpkper=kstpkper[0]).shape[0]

    # Build date index from stress periods
    ms = pd.Timestamp(model_start)
    dates = [ms + pd.DateOffset(months=int(sp)) for _, sp in kstpkper]

    # Unique well locations
    wells = lookup[["targetname", "row", "col"]].drop_duplicates(subset="targetname")

    # Pre-read all time steps
    all_heads = {}
    for kstp, kper in kstpkper:
        all_heads[(kstp, kper)] = hf.get_data(kstpkper=(kstp, kper))
    hf.close()

    result = {"datetime": dates}
    skipped = 0
    for _, well in wells.iterrows():
        r, c = int(well["row"]), int(well["col"])
        name = well["targetname"]

        test_val = float(all_heads[kstpkper[0]][0, r, c])
        if test_val <= -9000:
            skipped += 1
            continue

        for lay in range(nlay):
            col_name = f"{name}_Lay{lay + 1}"
            heads = [float(all_heads[kk][lay, r, c]) for kk in kstpkper]
            result[col_name] = heads

    df = pd.DataFrame(result).set_index("datetime")

    # Convert metres -> feet
    data_cols = list(df.columns)
    for c in data_cols:
        mask = df[c] > -9000
        df.loc[mask, c] = df.loc[mask, c] * M_TO_FT

    df.to_csv(out_path)
    print(f"Wrote {output_file}: {len(df)} periods, {len(df.columns)} columns "
          f"({len(wells) - skipped} active wells, {skipped} skipped)")
    return df


# ============================================================
# Group 1: Direct Heads (simhead)
# ============================================================

def extract_sim_heads(ws: str = ".") -> pd.DataFrame:
    """
    Read sim_head.csv (created by create_sim_head_csv or forward_run.py).

    Returns DataFrame indexed by date with columns per well_layer.
    If sim_head.csv doesn't exist, creates it from the .hds file.
    """
    sim_path = os.path.join(ws, "sim_head.csv")
    if not os.path.exists(sim_path):
        create_sim_head_csv(ws=ws)

    df = pd.read_csv(sim_path, index_col=0, parse_dates=True)
    df.index.name = "date"
    return df


# ============================================================
# Group 2: Head Trends / Temporal Derivatives (head_trend)
# ============================================================

def extract_head_trends(ws: str = ".") -> pd.DataFrame:
    """
    Compute annual head change (dh/dt) at each well from sim_head.csv.

    For each well and each year, computes:
        dh = mean_head(year) - mean_head(year-1)

    This captures whether the model reproduces drawdown/recovery trends
    even if absolute head levels have an offset.

    Writes: sim_head_trends.csv
    """
    sim = pd.read_csv(os.path.join(ws, "sim_head.csv"), index_col=0, parse_dates=True)

    # Get unique well names (strip _LayN suffix)
    well_cols = {}
    for c in sim.columns:
        well = c.rsplit("_Lay", 1)[0]
        layer = int(c.rsplit("_Lay", 1)[1])
        # Use Layer 1 by default (most representative)
        if well not in well_cols or layer == 1:
            well_cols[well] = c

    # Compute annual means then year-to-year differences
    annual_means = pd.DataFrame()
    for well, col in well_cols.items():
        series = sim[col].copy()
        series = series.loc[series > -9000]
        annual = series.resample("YS").mean()
        annual_means[well] = annual

    # Year-over-year change
    trends = annual_means.diff()
    trends = trends.iloc[1:]  # drop first NaN row
    trends.index.name = "date"

    trends = trends.fillna(-9999.0)
    out_path = os.path.join(ws, "sim_head_trends.csv")
    trends.to_csv(out_path)
    return trends


def compute_observed_head_trends(
    obs_csv: str = "observations/head/usgs_observed_head_raw.csv",
    lookup_csv: str = "observations/head/head_lookup_rowcol.csv",
) -> pd.DataFrame:
    """
    Compute observed annual head trends from USGS data.
    Returns DataFrame matching format of extract_head_trends() output.
    """
    obs = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs = obs.loc[obs.head_ft > -9000]
    lookup = pd.read_csv(lookup_csv)

    annual_means = pd.DataFrame()
    for well in lookup.targetname.unique():
        wobs = obs.loc[obs.targetname == well, ["datetime", "head_ft"]].set_index("datetime")
        if len(wobs) < 24:  # need at least 2 years
            continue
        annual = wobs["head_ft"].resample("YS").mean().dropna()
        if len(annual) >= 2:
            annual_means[well] = annual

    trends = annual_means.diff().iloc[1:]
    trends.index.name = "date"
    return trends


# ============================================================
# Group 3: Rolling Average Heads (rolling_avg)
# ============================================================

def extract_rolling_avg_heads(ws: str = ".") -> pd.DataFrame:
    """
    Compute rolling average heads at each well from sim_head.csv.

    Windows: 12, 36, 60 months.
    Output sampled quarterly (every 3 months) to keep observation count manageable.

    Writes: sim_rolling_avg.csv
    """
    sim = pd.read_csv(os.path.join(ws, "sim_head.csv"), index_col=0, parse_dates=True)

    # Use Layer 1 for each well
    well_cols = {}
    for c in sim.columns:
        well = c.rsplit("_Lay", 1)[0]
        layer = int(c.rsplit("_Lay", 1)[1])
        if well not in well_cols or layer == 1:
            well_cols[well] = c

    results = pd.DataFrame()
    for well, col in well_cols.items():
        series = sim[col].copy()
        series = series.loc[series > -9000]

        for window in [12, 36, 60]:
            rolled = series.rolling(window, min_periods=window // 2).mean()
            # Sample quarterly
            quarterly = rolled.resample("QS").mean().dropna()
            col_name = f"{well}_r{window}m"
            results[col_name] = quarterly

    results.index.name = "date"
    # Fill NaN with nodata sentinel so PEST instruction files can parse every cell
    results = results.fillna(-9999.0)
    out_path = os.path.join(ws, "sim_rolling_avg.csv")
    results.to_csv(out_path)
    return results


def compute_observed_rolling_avg(
    obs_csv: str = "observations/head/usgs_observed_head_raw.csv",
    lookup_csv: str = "observations/head/head_lookup_rowcol.csv",
) -> pd.DataFrame:
    """
    Compute observed rolling average heads from USGS data.
    Returns DataFrame matching format of extract_rolling_avg_heads() output.
    """
    obs = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs = obs.loc[obs.head_ft > -9000]
    lookup = pd.read_csv(lookup_csv)

    results = pd.DataFrame()
    for well in lookup.targetname.unique():
        wobs = obs.loc[obs.targetname == well, ["datetime", "head_ft"]].set_index("datetime")
        monthly = wobs["head_ft"].resample("MS").mean().dropna()

        for window in [12, 36, 60]:
            rolled = monthly.rolling(window, min_periods=window // 2).mean()
            quarterly = rolled.resample("QS").mean().dropna()
            col_name = f"{well}_r{window}m"
            results[col_name] = quarterly

    results.index.name = "date"
    return results


# ============================================================
# Group 4: Lateral Head Differences (lateral_diff)
# ============================================================

# Well pairs for lateral gradient observations
# Format: (well_west, well_east, description)
# Selected for: good temporal overlap (n>=20), meaningful flow paths, fault crossings
#
# Categories:
#   Long-range (dcol>30): full flow-path gradients across basin
#   Medium (dcol 15-30): sub-basin gradients, cross multiple faults
#   Short (dcol 8-15): cross individual faults or local gradients

LATERAL_PAIRS = [
    # --- Long-range: full basin flow path (W to E) ---
    ("002S001W27L001S", "003S003E07M001S", "fullbasin_W_to_FinglePt"),      # n=126, col 96->252
    ("002S001W27L001S", "003S003E07D001S", "fullbasin_W_to_FinglePt_N"),    # n=51, col 96->253
    ("003S001W12E001S", "003S003E08A001S", "midbasin_to_east"),             # n=34, col 113->272

    # --- Medium: sub-basin segments ---
    ("003S001W03K003S", "003S001E07E001S", "west_Banning_gradient"),         # n=482, col 97->123
    ("003S001W03K002S", "003S001E07E001S", "west_Banning_gradient_2"),       # n=375, col 99->123
    ("002S001W27L001S", "003S001W12K001S", "Beaumont_to_mid"),              # n=129, col 96->121
    ("003S001W12B002S", "003S001E17C001S", "mid_to_Banning_E"),             # n=167, col 119->138
    ("003S001W12K001S", "003S001E17C001S", "mid_to_Banning_E_2"),           # n=160, col 121->138
    ("002S001W27L001S", "003S001W12B002S", "Beaumont_area"),                # n=118, col 96->119
    ("002S001W27L001S", "002S001W35J003S", "Beaumont_to_NobleCrk"),         # n=114, col 96->112
    ("002S001W34A002S", "003S001W12K001S", "NobleCrk_to_mid"),              # n=119, col 101->121

    # --- Short: cross-fault / local gradients ---
    ("003S001W01N001S", "003S001E07E001S", "cross_fault_central"),          # n=232, col 113->123
    ("003S001W12E001S", "003S001E07E001S", "cross_fault_central_2"),        # n=195, col 113->123
    ("003S001E18D001S", "003S001E17C001S", "Banning_local_E"),              # n=93, col 124->138
    ("003S001E18B001S", "003S001E17C001S", "Banning_local_W"),              # n=86, col 130->138
    ("003S001E18D001S", "003S001E18A001S", "cross_SBAN"),                   # n=81, col 124->134
    ("003S001E18C001S", "003S001E18A001S", "cross_SBAN_2"),                 # n=76, col 126->134

    # --- Fingle Point area (critical constriction, outflow control) ---
    ("003S003E07M001S", "003S003E08M001S", "FP_07M_to_08M"),               # n=194, across constriction
    ("003S003E07M001S", "003S003E08A001S", "FP_07M_to_08A"),               # n=71, N side
    ("003S003E08A001S", "003S003E08M001S", "FP_08A_to_08M"),               # n=71, N-S at east end
    ("003S003E07D001S", "003S003E07M001S", "FP_07D_to_07M"),               # n=54, NW approach
    ("003S003E07D001S", "003S003E08A001S", "FP_07D_to_08A"),               # n=52, N diagonal
    ("003S003E07D001S", "003S003E08M001S", "FP_07D_to_08M"),               # n=47, long diagonal
    ("003S001E08M001S", "003S003E07M001S", "Banning_to_FP_07M"),           # n=37, long-range 754ft diff
    ("003S002E11H001S", "003S003E08L001S", "FP_11H_to_08L"),              # n=23, approach from Cabazon
    ("003S003E08L001S", "003S003E09M001S", "FP_08L_to_09M_nested"),       # n=26, east of constriction
    ("003S002E11H001S", "003S003E09M001S", "FP_11H_to_09M"),              # n=24, full Cabazon-Indio span
]


def extract_lateral_diffs(ws: str = ".") -> pd.DataFrame:
    """
    Compute lateral head differences between well pairs from sim_head.csv.

    For each pair (well_A, well_B):
        diff = head_A - head_B

    Positive diff = flow from A toward B (west to east typically).

    Writes: sim_lateral_diff.csv
    """
    sim = pd.read_csv(os.path.join(ws, "sim_head.csv"), index_col=0, parse_dates=True)

    # Use Layer 1 for each well
    well_cols = {}
    for c in sim.columns:
        well = c.rsplit("_Lay", 1)[0]
        layer = int(c.rsplit("_Lay", 1)[1])
        if well not in well_cols or layer == 1:
            well_cols[well] = c

    results = pd.DataFrame()
    for well_a, well_b, desc in LATERAL_PAIRS:
        col_a = well_cols.get(well_a)
        col_b = well_cols.get(well_b)
        if col_a is None or col_b is None:
            continue

        ha = sim[col_a].copy()
        hb = sim[col_b].copy()
        ha = ha.loc[ha > -9000]
        hb = hb.loc[hb > -9000]

        diff = ha - hb
        diff = diff.dropna()
        results[f"{desc}"] = diff

    results.index.name = "date"
    results = results.fillna(-9999.0)
    out_path = os.path.join(ws, "sim_lateral_diff.csv")
    results.to_csv(out_path)
    return results


def compute_observed_lateral_diffs(
    obs_csv: str = "observations/head/usgs_observed_head_raw.csv",
) -> pd.DataFrame:
    """
    Compute observed lateral head differences from USGS data.

    Uses nearest-time matching (within 45 days) for each well pair.
    Returns DataFrame matching format of extract_lateral_diffs() output.
    """
    obs = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs = obs.loc[obs.head_ft > -9000]

    results = pd.DataFrame()
    for well_a, well_b, desc in LATERAL_PAIRS:
        obs_a = obs.loc[obs.targetname == well_a, ["datetime", "head_ft"]].set_index("datetime").sort_index()
        obs_b = obs.loc[obs.targetname == well_b, ["datetime", "head_ft"]].set_index("datetime").sort_index()

        if len(obs_a) == 0 or len(obs_b) == 0:
            continue

        # Nearest-time merge within 45 days
        merged = pd.merge_asof(
            obs_a.reset_index().rename(columns={"datetime": "date", "head_ft": "ha"}),
            obs_b.reset_index().rename(columns={"datetime": "date", "head_ft": "hb"}),
            on="date", direction="nearest", tolerance=pd.Timedelta("45D"),
        ).dropna()

        if len(merged) > 0:
            merged = merged.set_index("date")
            results[desc] = merged["ha"] - merged["hb"]

    results.index.name = "date"
    return results
