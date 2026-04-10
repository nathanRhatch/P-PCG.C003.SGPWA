"""
mnw_pipeline.py - MNW pumping package builder for SGP model
=============================================================
Processes pumping data from Terry (PP) into MNW package records
for both upper and lower models.

Workflow:
    1. load_pumping_data()     -> read + normalize Terry's Excel
    2. load_m39_data()         -> read M3-9 monitoring well file
    3. load_well_lookup()      -> read lookup table with grid cells
    4. build_mnw_records()     -> match wells to cells, compute rates
    5. add_constant_wells()    -> add MBMI/other wells with fixed rates
    6. append_to_calibrated()  -> merge with calibrated model history
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

# ---- Constants ----
AF_TO_M3 = 1233.48184

# Name normalization: pumping data name -> lookup name
PUMP_NAME_MAP = {
    'COB 1': 'CoB 1',
    'COB 3': 'CoB 3',
    'COB 4': 'CoB 4',
    'COB 7': 'CoB 7',
    'COB 8': 'CoB 8',
    'COB 9': 'CoB 9',
    'COB 10': 'CoB 10',
    'DWA P04': 'P04',
    'DWA P05': 'P05',
    'DWA P16': 'P16',
}

# Wells with constant pumping rates (from terry_inputs.yml / calibrated model)
# Format: {well_name: annual_afy}  (will be distributed evenly across months)
CONSTANT_WELLS = {
    # MBMI / Potrero (upper model, Lay=1) -- from terry_inputs.yml
    'Potrero Canyon_1 (24N1)': 162.5,   # 650 AFY / 4 wells
    'Potrero Canyon_2 (24P3)': 162.5,
    'Potrero Canyon_3 (J1)': 162.5,
    'Potrero Canyon_4 (H1)': 162.5,
    'Millard_Neck': 700.0,
    # Hold at calibrated model rates
    'BHMWC3&5': 48.0,
    'CoB 1E': 439.0,
    'CoB 3E': 391.0,
    'Cobblestone': 119.0,
    'Arrowhead North': 119.0,
    'Arrowhead South': 119.0,
    'CoB C2A': 131.0,
}

# Robertson's Ready Mix -- year-specific from terry_inputs.yml
ROBERTSONS_AFY = {
    2020: 643, 2021: 672, 2022: 539, 2023: 562, 2024: 591,
}


# =============================================================================
# Loading
# =============================================================================

def load_pumping_data(
    path: Path = Path("../Data/received/2026-03 new data from PP pumping return flows/SGP_Monthly_Pumping_forModel_WY 2018-25.xlsx"),
) -> pd.DataFrame:
    """
    Load Terry's pumping Excel, normalize well names, convert AF to m3/d.

    Returns DataFrame with columns: date, wellid, q_af, q_m3d, days_in_month
    """
    df = pd.read_excel(path, sheet_name="MonData")
    df = df[['Primary_ID', 'Date', 'Amount _af']].copy()
    df.columns = ['wellid', 'date', 'q_af']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['q_af'] = pd.to_numeric(df['q_af'], errors='coerce').fillna(0)

    # Normalize well names
    df['wellid'] = df['wellid'].map(lambda x: PUMP_NAME_MAP.get(x, x))

    # Convert AF/month to m3/day
    df['days_in_month'] = df['date'].dt.days_in_month
    df['q_m3d'] = df['q_af'] * AF_TO_M3 / df['days_in_month']

    return df.dropna(subset=['date']).sort_values(['wellid', 'date']).reset_index(drop=True)


def load_m39_data(
    path: Path = Path("../Data/received/2026-03 new data from PP pumping return flows/M3-9_Monthly_Pumping_1980-2025.xlsx"),
) -> pd.DataFrame:
    """
    Load M3-9 monitoring well data (CoB M3, M7, M9).
    Returns same format as load_pumping_data().
    """
    df = pd.read_excel(path)
    df = df[['Primary_ID', 'Date', 'Amount _af']].copy()
    df.columns = ['wellid', 'date', 'q_af']
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['q_af'] = pd.to_numeric(df['q_af'], errors='coerce').fillna(0)
    df['days_in_month'] = df['date'].dt.days_in_month
    df['q_m3d'] = df['q_af'] * AF_TO_M3 / df['days_in_month']

    return df.dropna(subset=['date']).sort_values(['wellid', 'date']).reset_index(drop=True)


def merge_pumping_sources(pump_df: pd.DataFrame, m39_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge main pumping data with M3-9 data.
    M3-9 data takes priority for CoB M3, M7, M9 where dates overlap.
    """
    m39_wells = set(m39_df['wellid'].unique())

    # Remove M3-9 wells from main pumping data
    pump_no_m39 = pump_df.loc[~pump_df['wellid'].isin(m39_wells)].copy()

    # Combine
    merged = pd.concat([pump_no_m39, m39_df], ignore_index=True)
    return merged.sort_values(['wellid', 'date']).reset_index(drop=True)


def load_well_lookup(
    path: Path = Path("pumping/well_lookup_lower.xlsx"),
    model: str = "both",
) -> pd.DataFrame:
    """
    Load well lookup table with grid cell assignments.

    Parameters
    ----------
    model : 'upper' (Lay==1), 'lower' (Lay>1), or 'both'

    Returns DataFrame indexed by well Name with columns: Lay, Row, Col, MN, QWval, Rw, Skin
    """
    df = pd.read_excel(path, index_col="Name")

    if model == "upper":
        df = df.loc[df.Lay == 1]
    elif model == "lower":
        df = df.loc[df.Lay > 1]
        df = df.copy()
        df['Lay'] = df['Lay'] - 1  # remap for lower model (Lay 2 -> 1, etc.)

    return df


# =============================================================================
# Processing
# =============================================================================

def build_mnw_records(
    pumping_df: pd.DataFrame,
    lookup_df: pd.DataFrame,
    model_start: str = "1970-01-01",
) -> pd.DataFrame:
    """
    Match pumping data wells to grid cells and build MNW records.

    Returns DataFrame with columns:
        date, stress_period, layer, row, col, q_m3d, wellid, mn, qwval, rw, skin
    """
    ms = pd.Timestamp(model_start)
    records = []

    for _, row in pumping_df.iterrows():
        wellid = row['wellid']
        if wellid not in lookup_df.index:
            continue

        well_info = lookup_df.loc[wellid]
        if isinstance(well_info, pd.DataFrame):
            well_info = well_info.iloc[0]

        date = row['date']
        sp = (date.year - ms.year) * 12 + (date.month - ms.month)
        q = -abs(row['q_m3d'])  # negative = extraction

        records.append({
            'date': date,
            'stress_period': sp,
            'layer': int(well_info['Lay']),
            'row': int(well_info['Row']),
            'col': int(well_info['Col']),
            'q_m3d': q,
            'wellid': wellid,
            'mn': well_info.get('MN', 1),
            'qwval': well_info.get('QWval', 0),
            'rw': well_info.get('Rw', 0.2286),
            'skin': well_info.get('Skin', 79),
        })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values(['stress_period', 'wellid']).reset_index(drop=True)
    return df


def add_constant_wells(
    lookup_df: pd.DataFrame,
    date_range: pd.DatetimeIndex,
    model_start: str = "1970-01-01",
    robertsons_afy: dict = None,
) -> pd.DataFrame:
    """
    Generate MNW records for wells with constant or year-specific pumping rates.

    Parameters
    ----------
    lookup_df : well lookup with grid cells
    date_range : monthly dates to generate records for
    robertsons_afy : dict of {year: afy} for RobertsonReadyMix (optional)
    """
    ms = pd.Timestamp(model_start)
    if robertsons_afy is None:
        robertsons_afy = ROBERTSONS_AFY

    records = []
    for date in date_range:
        sp = (date.year - ms.year) * 12 + (date.month - ms.month)
        days = date.days_in_month

        # Constant wells
        for wellid, afy in CONSTANT_WELLS.items():
            if wellid not in lookup_df.index:
                continue
            well_info = lookup_df.loc[wellid]
            if isinstance(well_info, pd.DataFrame):
                well_info = well_info.iloc[0]

            q_m3d = afy * AF_TO_M3 / 365.25
            records.append({
                'date': date,
                'stress_period': sp,
                'layer': int(well_info['Lay']),
                'row': int(well_info['Row']),
                'col': int(well_info['Col']),
                'q_m3d': -q_m3d,
                'wellid': wellid,
                'mn': well_info.get('MN', 1),
                'qwval': well_info.get('QWval', 0),
                'rw': well_info.get('Rw', 0.2286),
                'skin': well_info.get('Skin', 79),
            })

        # Robertson's Ready Mix (year-specific)
        if 'RobertsonReadyMix' in lookup_df.index and date.year in robertsons_afy:
            well_info = lookup_df.loc['RobertsonReadyMix']
            if isinstance(well_info, pd.DataFrame):
                well_info = well_info.iloc[0]
            afy = robertsons_afy[date.year]
            q_m3d = afy * AF_TO_M3 / 365.25
            records.append({
                'date': date,
                'stress_period': sp,
                'layer': int(well_info['Lay']),
                'row': int(well_info['Row']),
                'col': int(well_info['Col']),
                'q_m3d': -q_m3d,
                'wellid': 'RobertsonReadyMix',
                'mn': well_info.get('MN', 1),
                'qwval': well_info.get('QWval', 0),
                'rw': well_info.get('Rw', 0.2286),
                'skin': well_info.get('Skin', 79),
            })

    return pd.DataFrame(records)


def append_to_calibrated(
    new_records: pd.DataFrame,
    calibrated_csv: Path,
    start_after: str = "2019-12-01",
) -> pd.DataFrame:
    """
    Load calibrated MNW CSV and append new records after the specified date.

    Returns combined DataFrame covering full model period.
    """
    cal = pd.read_csv(calibrated_csv, parse_dates=['date'])

    # Keep calibrated data up through start_after date
    cal = cal.loc[cal['date'] <= start_after].copy()

    # Filter new records to after start_after
    new = new_records.loc[new_records['date'] > pd.Timestamp(start_after)].copy()

    # Align columns
    common_cols = ['date', 'stress_period', 'layer', 'row', 'col', 'q_m3d', 'wellid']
    cal_aligned = cal.rename(columns={'column': 'col', 'qdes': 'q_m3d', 'flag2': 'wellid'})

    # Only keep common columns that exist
    available = [c for c in common_cols if c in cal_aligned.columns and c in new.columns]
    combined = pd.concat([cal_aligned[available], new[available]], ignore_index=True)
    combined = combined.sort_values(['stress_period', 'wellid']).reset_index(drop=True)

    return combined
