"""
write_wel_mnw_packages.py - Assemble WEL and MNW package files
================================================================
Combines all recharge and pumping data into MODFLOW-ready package files
for both upper and lower models.

WEL Package Components:
  Upper model:
    - Incidental recharge (10 sources, wel_pipeline.py)
    - Beaumont areal recharge (772 T&H cells, scaled from calibrated pattern)
    - Beaumont upper underflows (scaled from calibrated "Underflows" tag)

  Lower model:
    - Beaumont lower underflows (scaled from calibrated "Underflows" tag)
    - Lower T&H / Noble Creek (6 cells, Noble Creek Excel for 2020-2025)

MNW Package:
  Both models: from mnw_pipeline.py combined CSVs

Option (b) approach: uses calibrated model cell patterns with new time series
values. Cell locations don't change -- only flux magnitudes.

Gap-fills documented:
  - BanningBench 2020-2025: 18 AFY (5yr avg, REQUEST PENDING from Terry)
  - BanningCanyonFlume 2020-2025: 1022 AFY (constant, CONFIRM PENDING)
  - Cabazon 2020-2025: 287 AFY (5yr avg, REQUEST PENDING)
  - MSWD 2020-2025: 86 AFY (5yr avg, REQUEST PENDING)
  - RobertsonsReadyMix 2025: 591 AFY (repeat 2024, REQUEST PENDING)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

AF_TO_M3 = 1233.48184
MODEL_START = "1970-01-01"
NPER = 669  # Jan 1970 - Sep 2025


def _scale_calibrated_pattern(
    cal_wel_csv: Path,
    tag: str,
    annual_ts: pd.Series,
    model_start: str = MODEL_START,
) -> pd.DataFrame:
    """
    Scale a calibrated WEL tag's cell pattern by new annual time series.

    For each year in annual_ts:
      1. Get the calibrated monthly cell-level fluxes for a reference year
      2. Compute the calibrated annual total
      3. Scale all cells proportionally to match the new annual total
      4. For years beyond calibrated period, use last calibrated year's pattern

    Parameters
    ----------
    cal_wel_csv : calibrated model WEL CSV (upper.wel.csv or lower.wel.csv)
    tag : WEL tag to extract (e.g. "Thomas&Harder", "Underflows")
    annual_ts : Series indexed by year with target annual AF values
    model_start : model start date

    Returns
    -------
    DataFrame with columns: date, stress_period, layer, row, col, flux_m3d, source
    """
    cal = pd.read_csv(cal_wel_csv, parse_dates=["date"])
    cal_tag = cal.loc[(cal.flux > 0) & (cal.tag == tag)].copy()

    if len(cal_tag) == 0:
        return pd.DataFrame()

    cal_tag["year"] = cal_tag.date.dt.year
    cal_tag["days"] = cal_tag.date.dt.days_in_month
    cal_tag["af_month"] = cal_tag["flux"] * cal_tag["days"] / AF_TO_M3

    # Get cell pattern from last calibrated year (2019)
    ref_year = cal_tag.year.max()
    ref_data = cal_tag.loc[cal_tag.year == ref_year].copy()
    ref_annual_af = ref_data["af_month"].sum()

    ms = pd.Timestamp(model_start)
    records = []

    for year, target_af in annual_ts.items():
        if target_af == 0 or pd.isna(target_af):
            continue

        # Use calibrated data if available, else reference year pattern
        if year in cal_tag.year.values:
            yr_data = cal_tag.loc[cal_tag.year == year].copy()
            yr_annual = yr_data["af_month"].sum()
        else:
            yr_data = ref_data.copy()
            yr_data["date"] = yr_data["date"].apply(lambda d: d.replace(year=year))
            yr_data["days"] = yr_data["date"].dt.days_in_month
            yr_annual = ref_annual_af

        if yr_annual == 0:
            continue

        scale = target_af / yr_annual

        for _, row in yr_data.iterrows():
            date = row["date"]
            sp = (date.year - ms.year) * 12 + (date.month - ms.month)
            if sp < 0 or sp >= NPER:
                continue

            records.append({
                "date": date,
                "stress_period": sp,
                "layer": int(row["layer"]),
                "row": int(row["row"]),
                "col": int(row["column"]),
                "flux_m3d": row["flux"] * scale,
                "source": tag,
            })

    return pd.DataFrame(records)


def write_wel_file(records_df: pd.DataFrame, output_path: Path, comment: str = ""):
    """Write MODFLOW WEL text file from records DataFrame."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if len(records_df) == 0:
        print(f"  WARNING: No records to write for {output_path}")
        return

    stress_periods = sorted(records_df["stress_period"].unique())
    max_wells = records_df.groupby("stress_period").size().max()

    IWELCB = 70  # CBB output unit (must match NAM file DATA(binary) unit)

    with open(output_path, "w") as f:
        f.write(f"# {comment}\n")
        f.write(f"{max_wells:>10d}{IWELCB:>10d}\n")

        for sp in range(NPER):
            sp_df = records_df.loc[records_df["stress_period"] == sp]
            if len(sp_df) == 0:
                f.write(f"         0 Sp{sp + 1}\n")
            else:
                f.write(f"{len(sp_df):>10d} Sp{sp + 1}\n")
                for _, row in sp_df.iterrows():
                    date_str = f"{row['date'].year}_{row['date'].month}"
                    f.write(
                        f"{row['layer']:>5d}{row['row']:>8d}{row['col']:>8d}"
                        f"{row['flux_m3d']:>16.6f}  {row['source']}  {date_str}\n"
                    )

    print(f"  Written: {output_path} ({len(records_df)} records, {len(stress_periods)} active SPs)")


def write_mnw_file(records_csv: Path, output_path: Path, comment: str = ""):
    """Write MODFLOW MNW2 text file from combined CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(records_csv, parse_dates=["date"])

    # MNW header (simplified)
    stress_periods = sorted(df["stress_period"].unique())
    max_wells = df.groupby("stress_period").size().max()

    with open(output_path, "w") as f:
        f.write(f"# {comment}\n")
        f.write(f"{max_wells:>10d}  0  0\n")  # MNWMAX, IPAKCB, MNWPRNT
        f.write(f"{max_wells:>10d}\n")  # ITMP for first SP

        for sp in range(NPER):
            sp_df = df.loc[df["stress_period"] == sp]
            if len(sp_df) == 0:
                f.write(f"         0 Sp{sp + 1}\n")
            else:
                f.write(f"{len(sp_df):>10d} Sp{sp + 1}\n")
                for _, row in sp_df.iterrows():
                    q = row["q_m3d"]
                    wellid = row.get("wellid", "unknown")
                    mn = int(row.get("mn", 1))
                    rw = row.get("rw", 0.2286)
                    skin = row.get("skin", 79)
                    f.write(
                        f"{row['layer']:>5d}{row['row']:>8d}{row['col']:>8d}"
                        f"{q:>16.6f}  {mn}  {rw:.4f}  {skin:.0f}"
                        f"  {wellid}\n"
                    )

    print(f"  Written: {output_path} ({len(df)} records)")


def build_upper_wel(
    incidental_csv: Path = None,
    cal_upper_csv: Path = Path("pumping/gsp model/2021 calibrated model/upper.wel.csv"),
    areal_annual: pd.Series = None,
    underflow_annual: pd.Series = None,
) -> pd.DataFrame:
    """Build complete upper model WEL records."""
    parts = []

    # 1. Incidental recharge
    if incidental_csv and Path(incidental_csv).exists():
        incid = pd.read_csv(incidental_csv, parse_dates=["date"])
        parts.append(incid)
        print(f"  Incidental: {len(incid)} records")

    # 2. Beaumont areal recharge (T&H tag, 772 cells)
    if areal_annual is not None:
        areal = _scale_calibrated_pattern(cal_upper_csv, "Thomas&Harder", areal_annual)
        parts.append(areal)
        print(f"  Beaumont areal: {len(areal)} records")

    # 3. Upper underflows
    if underflow_annual is not None:
        uf = _scale_calibrated_pattern(cal_upper_csv, "Underflows", underflow_annual)
        parts.append(uf)
        print(f"  Upper underflows: {len(uf)} records")

    if parts:
        combined = pd.concat(parts, ignore_index=True)
        combined = combined.sort_values(["stress_period", "source", "row", "col"]).reset_index(drop=True)
        return combined
    return pd.DataFrame()


def build_lower_wel(
    cal_lower_csv: Path = Path("pumping/gsp model/2021 calibrated model/lower.wel.csv"),
    underflow_annual: pd.Series = None,
    noblecreek_monthly: pd.DataFrame = None,
) -> pd.DataFrame:
    """Build complete lower model WEL records."""
    parts = []

    # 1. Lower underflows
    if underflow_annual is not None:
        uf = _scale_calibrated_pattern(cal_lower_csv, "Underflows", underflow_annual)
        parts.append(uf)
        print(f"  Lower underflows: {len(uf)} records")

    # 2. Lower T&H (Noble Creek area, 6 cells)
    cal = pd.read_csv(cal_lower_csv, parse_dates=["date"])
    th = cal.loc[(cal.flux > 0) & (cal.tag == "Thomas&Harder")].copy()

    if noblecreek_monthly is not None and len(th) > 0:
        # For 1970-2019: keep calibrated values
        th_cal = th.copy()
        th_cal["stress_period"] = (
            (th_cal.date.dt.year - 1970) * 12 + (th_cal.date.dt.month - 1)
        )
        th_cal = th_cal.rename(columns={"column": "col", "flux": "flux_m3d"})
        th_cal["source"] = "Thomas&Harder"
        th_cal = th_cal[["date", "stress_period", "layer", "row", "col", "flux_m3d", "source"]]
        parts.append(th_cal)
        print(f"  Lower T&H calibrated: {len(th_cal)} records (1970-2019)")

        # For 2020-2025: scale by Noble Creek Excel data
        ref_year = th.date.dt.year.max()
        ref_data = th.loc[th.date.dt.year == ref_year]
        ref_annual = (ref_data.flux * ref_data.date.dt.days_in_month / AF_TO_M3).sum()

        nc_annual = noblecreek_monthly.groupby(noblecreek_monthly.date.dt.year)["recharge_af"].sum()

        for year in range(2020, 2026):
            if year in nc_annual.index:
                target_af = nc_annual[year]
            else:
                target_af = ref_annual  # fallback

            if ref_annual == 0:
                continue
            scale = target_af / ref_annual

            for month in range(1, 13):
                if year == 2025 and month > 9:
                    break
                dt = pd.Timestamp(year=year, month=month, day=1)
                sp = (year - 1970) * 12 + (month - 1)
                if sp >= NPER:
                    break

                # Use ref year pattern for this month
                ref_month = ref_data.loc[ref_data.date.dt.month == month]
                for _, row in ref_month.iterrows():
                    parts.append(pd.DataFrame([{
                        "date": dt,
                        "stress_period": sp,
                        "layer": int(row["layer"]),
                        "row": int(row["row"]),
                        "col": int(row["column"]),
                        "flux_m3d": row["flux"] * scale,
                        "source": "Thomas&Harder",
                    }]))

        print(f"  Lower T&H extended (2020-2025): scaled by Noble Creek")
    else:
        # No Noble Creek data, keep calibrated only
        th_cal = th.copy()
        th_cal["stress_period"] = (th_cal.date.dt.year - 1970) * 12 + (th_cal.date.dt.month - 1)
        th_cal = th_cal.rename(columns={"column": "col", "flux": "flux_m3d"})
        th_cal["source"] = "Thomas&Harder"
        parts.append(th_cal[["date", "stress_period", "layer", "row", "col", "flux_m3d", "source"]])

    if parts:
        combined = pd.concat(parts, ignore_index=True)
        combined = combined.sort_values(["stress_period", "source", "row", "col"]).reset_index(drop=True)
        return combined
    return pd.DataFrame()


if __name__ == "__main__":
    import os, sys
    os.chdir(Path(__file__).parent.parent)
    sys.path.insert(0, "src")

    from wel_pipeline import load_config, load_master_volumes, load_master_lookup, build_monthly_wel_records

    print("=" * 60)
    print("Building WEL and MNW package files")
    print("=" * 60)

    # Load time series
    ts = pd.read_csv("recharge_returnflows/output/beaumont_recharge_timeseries_annual.csv", index_col="year")

    # Incidental recharge
    print("\n--- Incidental Recharge ---")
    cfg = load_config(Path("configs/wel_sources.yml"))
    volumes = load_master_volumes(Path(cfg["paths"]["master_volumes"]))
    lookup = load_master_lookup(Path(cfg["paths"]["master_lookup"]))
    source_tags = [s["tag"] for s in cfg["sources"]]
    incid = build_monthly_wel_records(volumes, lookup, cfg["model"]["start_date"], source_tags)
    incid_csv = Path("recharge_returnflows/output/incidental_recharge_records.csv")
    incid.to_csv(incid_csv, index=False)
    print(f"  {len(incid)} records")

    # Build upper WEL
    print("\n--- Upper WEL ---")
    upper_wel = build_upper_wel(
        incidental_csv=incid_csv,
        areal_annual=ts["beaumont_areal_af"],
        underflow_annual=ts["underflows_estimated_af"].fillna(ts["underflows_updated_af"]),
    )
    write_wel_file(upper_wel, Path("models/extended/upper/WEL_extended.wel"),
                   "Upper model WEL - incidental + Beaumont areal + underflows")

    # Build lower WEL
    print("\n--- Lower WEL ---")
    nc = pd.read_excel("../Data/received/2026-03-13 noblecreek/Noble Creek Area Recharge.xlsx",
                       sheet_name="Data", parse_dates=["Date"])
    nc = nc.rename(columns={"Date": "date", "Recharge": "recharge_af"})
    lower_wel = build_lower_wel(
        underflow_annual=ts["underflows_estimated_af"].fillna(ts["underflows_updated_af"]),
        noblecreek_monthly=nc,
    )
    write_wel_file(lower_wel, Path("models/extended/lower/WEL_extended.wel"),
                   "Lower model WEL - underflows + T&H/Noble Creek")

    # MNW files
    print("\n--- MNW ---")
    for model in ["upper", "lower"]:
        csv_path = Path(f"pumping/output/{model}_mnw_combined.csv")
        if csv_path.exists():
            write_mnw_file(csv_path, Path(f"models/extended/{model}/MNW_extended.mnw"),
                          f"{model.title()} model MNW pumping")
        else:
            print(f"  WARNING: {csv_path} not found")

    print("\nDone!")
