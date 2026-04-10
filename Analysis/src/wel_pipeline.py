"""
wel_pipeline.py - Streamlined WEL package builder for incidental recharge
==========================================================================
Processes all incidental recharge and specified flux sources into
MODFLOW WEL package records.

Workflow:
    1. load_config()           -> read YAML config
    2. load_master_volumes()   -> read consolidated annual volumes
    3. load_master_lookup()    -> read cell mapping
    4. build_monthly_wel_records() -> expand annual -> monthly, distribute to cells
    5. write_wel_file()        -> write MODFLOW WEL text file

Beaumont components (areal recharge, boundary underflows) are handled
separately and are NOT part of this pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

import yaml

# ---- Unit conversion constants ----
AF_TO_M3 = 1233.48184       # 1 acre-foot = 1233.48184 m3
FT3_TO_M3 = 0.0283168466    # 1 ft3 = 0.0283168466 m3


# =============================================================================
# Loading
# =============================================================================

def load_config(config_path: Path) -> dict:
    """Load the YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_master_volumes(path: Path) -> pd.DataFrame:
    """
    Load master recharge volumes CSV.

    Expected columns: date, source, volume_afy
    Returns DataFrame with date as datetime index.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "source", "volume_afy"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Master volumes CSV missing columns: {missing}")
    return df


def load_master_lookup(path: Path) -> pd.DataFrame:
    """
    Load master cell lookup CSV.

    Expected columns: source, layer, row, col
    Returns DataFrame with integer layer/row/col (1-based).
    """
    df = pd.read_csv(path)
    required = {"source", "layer", "row", "col"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Master lookup CSV missing columns: {missing}")
    df[["layer", "row", "col"]] = df[["layer", "row", "col"]].astype(int)
    return df


# =============================================================================
# Processing
# =============================================================================

def build_monthly_wel_records(
    volumes_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    model_start: str = "1970-01-01",
    sources: list[str] | None = None,
) -> pd.DataFrame:
    """
    Convert annual volumes + cell lookup into monthly WEL records.

    For each source and year:
      1. Expand to 12 monthly rows (1st of each month)
      2. Look up cells for that source
      3. Compute flux_m3d = volume_afy * AF_TO_M3 / 365.25 / n_cells
      4. Compute stress_period = months since model_start

    Parameters
    ----------
    volumes_df : DataFrame with columns [date, source, volume_afy]
    lookup_df  : DataFrame with columns [source, layer, row, col]
    model_start: model start date string (default "1970-01-01")
    sources    : optional list of source tags to include (None = all)

    Returns
    -------
    DataFrame with canonical columns:
        date, stress_period, layer, row, col, flux_m3d, source, date_str
    """
    model_start_ts = pd.Timestamp(model_start)

    if sources is not None:
        volumes_df = volumes_df.loc[volumes_df["source"].isin(sources)].copy()

    records = []

    for _, row in volumes_df.iterrows():
        year = pd.Timestamp(row["date"]).year
        source = row["source"]
        volume_afy = row["volume_afy"]

        # Get cells for this source
        cells = lookup_df.loc[lookup_df["source"] == source, ["layer", "row", "col"]]
        n_cells = len(cells)
        if n_cells == 0:
            continue

        # Annual volume per cell in m3/day
        flux_m3d = volume_afy * AF_TO_M3 / 365.25 / n_cells

        # Skip zero-flux records
        if abs(flux_m3d) < 1e-10:
            continue

        # Expand to 12 monthly records per cell
        for month in range(1, 13):
            date = pd.Timestamp(year=year, month=month, day=1)
            sp = (date.year - model_start_ts.year) * 12 + (date.month - model_start_ts.month)
            date_str = f"{year}_{month}"

            for _, cell in cells.iterrows():
                records.append({
                    "date": date,
                    "stress_period": sp,
                    "layer": cell["layer"],
                    "row": cell["row"],
                    "col": cell["col"],
                    "flux_m3d": flux_m3d,
                    "source": source,
                    "date_str": date_str,
                })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values(["stress_period", "source", "layer", "row", "col"]).reset_index(drop=True)

    return df


# =============================================================================
# Output
# =============================================================================

def write_wel_file(
    records_df: pd.DataFrame,
    output_path: Path,
    header_comment: str = "WEL package - incidental recharge",
) -> None:
    """
    Write MODFLOW WEL text file from canonical records DataFrame.

    Format per stress period:
        ITMP  SpN
        layer  row  col  flux  source_tag  date_str

    Parameters
    ----------
    records_df  : DataFrame with columns [stress_period, layer, row, col, flux_m3d, source, date_str]
    output_path : path to write the WEL file
    header_comment : comment for the file header
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stress_periods = sorted(records_df["stress_period"].unique())
    max_wells = records_df.groupby("stress_period").size().max()

    with open(output_path, "w") as f:
        f.write(f"# {header_comment}\n")
        f.write(f"{max_wells:>10d}{len(stress_periods):>10d}\n")

        for sp in stress_periods:
            sp_df = records_df.loc[records_df["stress_period"] == sp]
            f.write(f"{len(sp_df):>10d} Sp{sp + 1}\n")

            for _, row in sp_df.iterrows():
                f.write(
                    f"{row['layer']:>5d}"
                    f"{row['row']:>8d}"
                    f"{row['col']:>8d}"
                    f"{row['flux_m3d']:>16.6f}"
                    f"  {row['source']}"
                    f"  {row['date_str']}\n"
                )


def write_summary(records_df: pd.DataFrame, output_path: Path) -> None:
    """
    Write QC summary: annual totals (AF/yr) by source.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = records_df.copy()
    df["year"] = df["date"].dt.year
    # Convert back to AF/yr for summary (flux_m3d * 365.25 / AF_TO_M3 * n_cells already embedded)
    # Each record is one cell-month, so sum flux_m3d * days_per_month across all cells and months
    # Simpler: sum flux_m3d * 365.25 / 12 / AF_TO_M3 per record, then sum by year/source
    df["volume_af_month"] = df["flux_m3d"] * (365.25 / 12) / AF_TO_M3 * AF_TO_M3 / AF_TO_M3
    # Actually: flux_m3d is constant rate (m3/day). Volume per month ~ flux_m3d * 30.4375 days.
    # Annual volume = flux_m3d * 365.25 / AF_TO_M3 (in AF)
    df["volume_afy_cell"] = df["flux_m3d"] * 365.25 / AF_TO_M3

    summary = (
        df.groupby(["year", "source"])["volume_afy_cell"]
        .sum()
        .reset_index()
        .rename(columns={"volume_afy_cell": "total_afy"})
        .pivot(index="year", columns="source", values="total_afy")
        .fillna(0)
    )
    summary["TOTAL"] = summary.sum(axis=1)
    summary.to_csv(output_path, float_format="%.2f")


# =============================================================================
# Convenience: one-call pipeline
# =============================================================================

def run_pipeline(config_path: Path) -> pd.DataFrame:
    """
    Run the full pipeline from config file to WEL records.

    Returns the canonical records DataFrame.
    Also writes WEL file and summary CSV to the configured output directory.
    """
    cfg = load_config(config_path)
    base = config_path.parent.parent  # Analysis/

    volumes = load_master_volumes(base / cfg["paths"]["master_volumes"])
    lookup = load_master_lookup(base / cfg["paths"]["master_lookup"])

    source_tags = [s["tag"] for s in cfg["sources"]]
    model_start = cfg["model"]["start_date"]

    records = build_monthly_wel_records(volumes, lookup, model_start, source_tags)

    out_dir = base / cfg["paths"]["output_dir"]
    write_wel_file(records, out_dir / "incidental_recharge.wel")
    write_summary(records, out_dir / "incidental_recharge_summary.csv")
    records.to_csv(out_dir / "incidental_recharge_records.csv", index=False)

    return records
