"""
beaumont_pipeline.py - Beaumont model recharge components for SGP WEL package
==============================================================================
Processes three Beaumont-sourced recharge components:
  1. Areal recharge  (from beaumont_recharge.shp rchsp fields)
  2. Boundary underflows  (from ZB_L1..4.2.csv zone budget data)
  3. Noble Creek recharge  (from Noble Creek Area Recharge.xlsx)

Each function returns a canonical DataFrame:
    date, stress_period, layer, row, col, flux_m3d, source
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path

from src.spatial_utils import SpatialBuilder
from src.get import load_model_structure

# ---- Constants ----
MAIN_CRS = "epsg:26911"
AF_TO_M3 = 1233.48184
FT3_TO_M3 = 0.0283168466

BEAUMONT_START = "1978-01-01"
MODEL_START = "1970-01-01"

# Noble Creek grid cells (row, col) -- 0-indexed
NOBLECREEK_CELLS = [(78, 94), (78, 95), (79, 94), (79, 95), (80, 94)]

# Zone budget boundary mapping: zone_name -> (from_zone, to_zone)
# from_zone = Beaumont side, to_zone = SGP side
BOUNDARY_ZONE_MAP = {
    "northern_boundary": (2, 1),
    "northwestern_boundary": (4, 3),
    "southwestern_boundary": (8, 7),
    "southern_boundary": (6, 5),
}


# =============================================================================
# Helpers
# =============================================================================

def _sp_to_date(sp_series: pd.Series, start: str = BEAUMONT_START) -> pd.Series:
    """Map Beaumont stress period numbers (1-based) to calendar dates."""
    start_ts = pd.Timestamp(start)
    return sp_series.apply(lambda sp: start_ts + pd.DateOffset(months=int(sp) - 1))


def _date_to_model_sp(dates: pd.Series, model_start: str = MODEL_START) -> pd.Series:
    """Map calendar dates to model stress period index (0-based)."""
    ms = pd.Timestamp(model_start)
    return ((dates.dt.year - ms.year) * 12 + (dates.dt.month - ms.month)).astype(int)


# =============================================================================
# 1. Areal Recharge
# =============================================================================

def build_areal_recharge_wel(
    input_shp: Path = Path("../Data/received/2026-beaumont flows from TH/BBGM_To_INTERA/recharge/beaumont_recharge.shp"),
    upper_model_ws: Path = Path("models/calibration/2021 calibrated model/upper"),
    layer: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convert Beaumont areal recharge shapefile into WEL records.

    The shapefile has columns rchsp1..rchspN (recharge rate in ft/day per stress period).
    Each polygon is intersected with the Upper Model grid, and recharge is
    area-weighted to individual grid cells.

    Returns
    -------
    (wel_all, wel_noblecreek, wel_upper_no_nc)
        All three are DataFrames with canonical columns.
        wel_upper_no_nc excludes Noble Creek cells.
    """
    # Load shapefile
    gdf = gpd.read_file(input_shp)
    if gdf.crs is None:
        raise ValueError(f"Shapefile {input_shp} has no CRS")
    gdf = gdf.to_crs(MAIN_CRS)

    # Identify rchsp columns and sort numerically
    rchsp_cols = sorted(
        [c for c in gdf.columns if re.match(r"rchsp\d+", c, re.IGNORECASE)],
        key=lambda c: int(re.search(r"\d+", c).group()),
    )
    if not rchsp_cols:
        raise ValueError("No rchsp columns found in shapefile")

    print(f"  Found {len(rchsp_cols)} rchsp columns ({rchsp_cols[0]} to {rchsp_cols[-1]})")

    # Wide → long: one row per (polygon, stress_period)
    id_cols = [c for c in gdf.columns if c not in rchsp_cols]
    long = gdf.melt(id_vars=id_cols, value_vars=rchsp_cols, var_name="sp_col", value_name="rch_ftd")
    long["sp"] = long["sp_col"].str.extract(r"(\d+)").astype(int)
    long["date"] = _sp_to_date(long["sp"])
    long = long.loc[long["rch_ftd"].notna() & (long["rch_ftd"].abs() > 1e-12)].copy()

    # Load upper model grid
    model = load_model_structure(upper_model_ws)
    grid_gdf = SpatialBuilder(model, crs=MAIN_CRS).grid_gdf
    grid_gdf = grid_gdf.rename(columns={"row": "i", "col": "j"})[["i", "j", "geometry"]]

    # Spatial intersection: polygon × grid cells
    inter = gpd.overlay(
        long[["geometry", "sp", "date", "rch_ftd"]],
        grid_gdf,
        how="intersection",
    )
    # Use actual intersection area (fixes hardcoded 164**2 bug)
    inter["area_m2"] = inter.geometry.area

    # Compute total polygon area per (sp, rch_ftd) group for weighting
    poly_areas = (
        long.groupby(["sp", "rch_ftd"])
        .apply(lambda g: g.geometry.area.sum())
        .rename("poly_area_total")
        .reset_index()
    )
    inter = inter.merge(poly_areas, on=["sp", "rch_ftd"], how="left")
    inter["weight"] = inter["area_m2"] / inter["poly_area_total"]

    # Convert ft/day recharge rate to m³/day volume per cell
    # rch_ftd (ft/day) * area_m2 (m²) would mix units; need ft/day * area_ft2
    # Actually: rch_ftd is in ft/day, cell intersection area is in m².
    # Convert area to ft²: area_ft2 = area_m2 / (0.3048²)
    inter["area_ft2"] = inter["area_m2"] / (0.3048 ** 2)
    inter["q_ft3d"] = inter["rch_ftd"] * inter["area_ft2"]
    inter["flux_m3d"] = inter["q_ft3d"] * FT3_TO_M3

    # Aggregate to (date, i, j)
    cell_rch = (
        inter.groupby(["date", "i", "j"])["flux_m3d"]
        .sum()
        .reset_index()
    )

    # Map to model stress periods
    cell_rch["stress_period"] = _date_to_model_sp(cell_rch["date"])
    cell_rch["layer"] = layer
    cell_rch["row"] = cell_rch["i"] + 1  # convert 0-indexed to 1-based
    cell_rch["col"] = cell_rch["j"] + 1
    cell_rch["source"] = "Beaumont_areal"

    # Split Noble Creek
    nc_mask = cell_rch.set_index(["i", "j"]).index.isin(NOBLECREEK_CELLS)
    nc_mask = nc_mask.values

    wel_all = cell_rch[["date", "stress_period", "layer", "row", "col", "flux_m3d", "source"]].copy()
    wel_noblecreek = wel_all.loc[nc_mask].copy()
    wel_noblecreek["source"] = "Beaumont_areal_NobleCrk"
    wel_upper_no_nc = wel_all.loc[~nc_mask].copy()

    return wel_all, wel_noblecreek, wel_upper_no_nc


# =============================================================================
# 2. Boundary Underflows (from Zone Budget CSVs)
# =============================================================================

def build_boundary_underflow_wel(
    zb_dir: Path = Path("../Data/received/2026-beaumont flows from TH/BBGM_To_INTERA_03112026/BBGM_To_INTERA_03112026"),
    boundary_shp_dir: Path = Path("../Data/received/2026-beaumont flows from TH/BBGM_To_INTERA/zone budget boundary groups"),
    upper_model_ws: Path = Path("models/calibration/2021 calibrated model/upper"),
    lower_model_ws: Path = Path("models/calibration/2021 calibrated model/lower"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convert zone budget CSV data into boundary underflow WEL records.

    Reads ZB_L1..4.2.csv, computes net flow from Beaumont into SGP for
    each boundary zone and layer, then distributes equally to grid cells.

    Returns
    -------
    (upper_wel, lower_wel, summary)
    """
    records = []

    for layer_num in range(1, 5):
        csv_path = zb_dir / f"ZB_L{layer_num}.2.csv"
        if not csv_path.exists():
            print(f"  WARNING: {csv_path} not found, skipping layer {layer_num}")
            continue

        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]

        # Build period → date mapping
        period_dates = df[["PERIOD", "TOTIM"]].drop_duplicates().sort_values("PERIOD")
        period_dates["date"] = _sp_to_date(period_dates["PERIOD"])

        # Compute period length (days) from TOTIM differences
        totim_vals = period_dates["TOTIM"].values
        perlen = np.diff(totim_vals, prepend=0)
        period_dates["perlen"] = perlen

        for zone_name, (from_zone, to_zone) in BOUNDARY_ZONE_MAP.items():
            # Get rows for the SGP-side zone (to_zone) -- this is where we measure
            # flow crossing from Beaumont (from_zone) into SGP (to_zone)
            zone_df = df.loc[df["ZONE"] == to_zone].copy()

            # Find FROM/TO columns with flexible spacing
            from_col = None
            to_col = None
            for c in zone_df.columns:
                if re.match(rf"FROM\s+ZONE\s+{from_zone}$", c):
                    from_col = c
                if re.match(rf"TO\s+ZONE\s+{from_zone}$", c):
                    to_col = c

            if from_col is None or to_col is None:
                print(f"  WARNING: Could not find FROM/TO columns for zone {from_zone} in layer {layer_num}")
                continue

            # Net flow INTO SGP = inflow from Beaumont - outflow to Beaumont
            # FROM ZONE {from_zone} = flow coming IN from Beaumont zone
            # TO ZONE {from_zone} = flow going OUT to Beaumont zone
            zone_df = zone_df.merge(period_dates[["PERIOD", "date", "perlen"]], on="PERIOD")
            zone_df["net_ft3d"] = zone_df[from_col] - zone_df[to_col]

            for _, row in zone_df.iterrows():
                records.append({
                    "date": row["date"],
                    "layer_beaumont": layer_num,
                    "zone": zone_name,
                    "net_ft3d": row["net_ft3d"],
                    "perlen": row["perlen"],
                })

    if not records:
        raise ValueError("No boundary underflow records produced")

    zb_df = pd.DataFrame(records)
    zb_df["flux_m3d"] = zb_df["net_ft3d"] * FT3_TO_M3

    # Route layers to upper/lower model
    # Beaumont layers 1-3 → upper model (layer 1)
    # Beaumont layer 4 → lower model (layer 1)
    zb_df["model"] = zb_df["layer_beaumont"].apply(lambda x: "upper" if x <= 3 else "lower")
    zb_df["layer"] = 1  # always layer 1 in the target model

    # Load model grids and compute boundary cells
    upper_model = load_model_structure(upper_model_ws)
    lower_model = load_model_structure(lower_model_ws)
    upper_grid = SpatialBuilder(upper_model, crs=MAIN_CRS).grid_gdf.rename(columns={"row": "i", "col": "j"})
    lower_grid = SpatialBuilder(lower_model, crs=MAIN_CRS).grid_gdf.rename(columns={"row": "i", "col": "j"})

    # Precompute boundary cells per zone
    boundary_cells = {}
    for zone_name in BOUNDARY_ZONE_MAP:
        shp_path = boundary_shp_dir / f"{zone_name}_cells.shp"
        if not shp_path.exists():
            print(f"  WARNING: {shp_path} not found")
            continue
        zone_shp = gpd.read_file(shp_path).to_crs(MAIN_CRS)
        upper_inter = gpd.sjoin(upper_grid, zone_shp, how="inner", predicate="intersects")
        lower_inter = gpd.sjoin(lower_grid, zone_shp, how="inner", predicate="intersects")
        boundary_cells[zone_name] = {
            "upper": upper_inter[["i", "j"]].drop_duplicates(),
            "lower": lower_inter[["i", "j"]].drop_duplicates(),
        }

    # Distribute flow equally to boundary cells
    upper_records = []
    lower_records = []

    for _, row in zb_df.iterrows():
        zone = row["zone"]
        model = row["model"]
        if zone not in boundary_cells:
            continue

        cells = boundary_cells[zone][model]
        n_cells = len(cells)
        if n_cells == 0:
            continue

        q_per_cell = row["flux_m3d"] / n_cells
        sp = _date_to_model_sp(pd.Series([row["date"]])).iloc[0]

        for _, cell in cells.iterrows():
            rec = {
                "date": row["date"],
                "stress_period": sp,
                "layer": row["layer"],
                "row": int(cell["i"]) + 1,
                "col": int(cell["j"]) + 1,
                "flux_m3d": q_per_cell,
                "source": f"Beaumont_underflow_{zone.split('_')[0]}",
            }
            if model == "upper":
                upper_records.append(rec)
            else:
                lower_records.append(rec)

    upper_wel = pd.DataFrame(upper_records)
    lower_wel = pd.DataFrame(lower_records)

    # Summary
    summary = (
        zb_df.groupby(["date", "zone", "model"])
        .agg(total_m3d=("flux_m3d", "sum"), total_ft3d=("net_ft3d", "sum"))
        .reset_index()
    )
    summary["total_afd"] = summary["total_ft3d"] / 43560

    return upper_wel, lower_wel, summary


# =============================================================================
# 3. Noble Creek Recharge
# =============================================================================

def build_noble_creek_wel(
    excel_path: Path = Path("../Data/received/2026-03-13 noblecreek/Noble Creek Area Recharge.xlsx"),
    layer: int = 1,
) -> pd.DataFrame:
    """
    Convert Noble Creek recharge Excel data into WEL records.

    Reads monthly recharge (AF) from the "Data" sheet and distributes
    equally across 5 Noble Creek grid cells.

    Returns
    -------
    DataFrame with canonical columns.
    """
    df = pd.read_excel(excel_path, sheet_name="Data", parse_dates=["Date"])
    df = df.rename(columns={"Date": "date", "Recharge": "recharge_af"})
    df = df[["date", "recharge_af"]].dropna()

    n_cells = len(NOBLECREEK_CELLS)
    df["days_in_month"] = df["date"].dt.days_in_month
    df["flux_m3d_per_cell"] = df["recharge_af"] * AF_TO_M3 / df["days_in_month"] / n_cells
    df["stress_period"] = _date_to_model_sp(df["date"])

    records = []
    for _, row in df.iterrows():
        if abs(row["flux_m3d_per_cell"]) < 1e-12:
            continue
        for (i, j) in NOBLECREEK_CELLS:
            records.append({
                "date": row["date"],
                "stress_period": row["stress_period"],
                "layer": layer,
                "row": i + 1,  # 1-based
                "col": j + 1,  # 1-based
                "flux_m3d": row["flux_m3d_per_cell"],
                "source": "NobleCrk",
            })

    return pd.DataFrame(records)
