from __future__ import annotations

import re
from dataclasses import dataclass
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
from pathlib import Path


MAIN_CRS = "epsg:26911"
from src.get import (
    load_model_structure, PumpingBuilder
)
from src.spatial_utils import SpatialBuilder
# Incidental recharge pipeline (non-Beaumont sources)
from src.wel_pipeline import (
    load_config, load_master_volumes, load_master_lookup,
    build_monthly_wel_records, write_wel_file, write_summary,
    run_pipeline,
)

# Beaumont recharge pipeline (areal recharge, underflows, Noble Creek)
from src.beaumont_pipeline import (
    build_areal_recharge_wel,
    build_boundary_underflow_wel,
    build_noble_creek_wel,
)


def build_incidental_recharge_wel(config_path: Path = Path('configs/wel_sources.yml')):
    """
    Build incidental recharge WEL records using the streamlined pipeline.

    Returns canonical DataFrame with columns:
        date, stress_period, layer, row, col, flux_m3d, source, date_str
    """
    return run_pipeline(config_path)


def organize_legacy_inputs(legacy_dir = Path('../Data/legacy/wel/incidental recharge scripts'),
                           outfilebase = Path('recharge_returnflows/legacy')):
    """
    LEGACY: Read all XLSX sources and write annualvolumes.csv + lookup CSV.

    Kept for reference. For new work, use build_master_recharge_data.ipynb
    to create the consolidated master files, then build_recharge_wel.ipynb
    to generate WEL records.
    """
    annual = pd.DataFrame()
    lookup = pd.DataFrame()
    for subdir in legacy_dir.iterdir():

        # Only process subdirectories
        if not subdir.is_dir():
            continue

        # Skip directory named "DF"
        if subdir.name == "DF" or subdir.name=="Underflows":
            continue

        print(f"\nLooking in: {subdir.name}")

        # Only look at files directly inside this subdir (no deeper recursion)
        for file in subdir.glob("*.xlsx"):
            print("   ", file.name)

            name = file.name.split('.')[0]
            df = pd.read_excel(file, sheet_name = "Sheet1", index_col=0, parse_dates=True)
            cells = pd.read_excel(file, sheet_name="Cells").astype(int)

            df.columns = ["q_afy"]
            df['group'] = name

            cells['group'] = name

            annual = pd.concat([annual,df])
            lookup = pd.concat([lookup,cells])

    outfilebase.mkdir(exist_ok=True, parents=True)

    annual.to_csv(outfilebase / "annualvolumes.csv")
    lookup.to_csv(outfilebase / "recharge_returnflows_lookup.csv")

    return annual, lookup
