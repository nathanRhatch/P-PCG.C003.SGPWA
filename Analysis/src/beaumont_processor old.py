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

beaumont_dir = Path('../Data/received/2026-beaumont flows from TH/BBGM_To_INTERA')
beaumont_start =   "1/1/1978"
beaumont_end   = "12/31/2022"
noblecreek_rc = [(78,94),(78,95),(79,94),(79,95),(80,94)]
FT3_TO_M3 = 0.0283168466
M3_TO_AF = 0.000810714


def build_upper_beaumont_areal_recharge_from_rchsp(
    input_shp: Path = beaumont_dir / "recharge" / "beaumont_recharge.shp",
    upper_model_ws: Path = Path('models/calibration/2021 calibrated model/upper'),
    beaumont_start: str = "1978-01-01",
    model_start: str = "1970-01-01",
    layer: int = 0,
    value_units: str = "ft/day",   # <-- set correctly
):
    """
    Convert Beaumont recharge polygons with fields rchsp1...rchspN
    into Upper Model WEL entries (m3/day).

    Returns:
        wel_long (per,k,i,j,q,date)
        monthly_summary
    """

    input_shp = Path(input_shp)
    upper_model_ws = Path(upper_model_ws)

    # -------------------------
    # Load Beaumont polygons
    # -------------------------
    poly = gpd.read_file(input_shp)

    if poly.crs is None:
        raise ValueError("Recharge shapefile missing CRS")
    poly = poly.to_crs(MAIN_CRS)

    # -------------------------
    # Identify rchsp fields
    # -------------------------
    rch_cols = [c for c in poly.columns if re.match(r"rchsp\d+", c.lower())]
    if not rch_cols:
        raise ValueError("No rchsp### fields found")

    # Sort numerically
    rch_cols = sorted(
        rch_cols,
        key=lambda x: int(re.findall(r"\d+", x)[0])
    )

    # -------------------------
    # Wide → Long
    # -------------------------
    poly_long = poly.melt(
        id_vars=[c for c in poly.columns if c not in rch_cols],
        value_vars=rch_cols,
        var_name="rchsp",
        value_name="value"
    )

    # Extract stress period number
    poly_long["sp"] = poly_long["rchsp"].str.extract(r"(\d+)").astype(int)

    # Map sp → calendar date
    beaumont_start = pd.to_datetime(beaumont_start)
    poly_long["date"] = [
        beaumont_start + pd.DateOffset(months=int(sp - 1))
        for sp in poly_long["sp"]
    ]

    # Drop zero or null recharge
    poly_long = poly_long.loc[poly_long["value"].fillna(0) != 0].copy()

    # -------------------------
    # Load Upper Model grid
    # -------------------------
    model = load_model_structure(upper_model_ws)
    nper = len(
        pd.date_range(model_start, "2025-10-01",freq="MS")
    )

    grid_gdf = SpatialBuilder(model, crs=MAIN_CRS)._build_grid_gdf().copy()

    # standardize row/col
    grid_gdf = grid_gdf.rename(columns={"row": "i", "col": "j"})
    grid_gdf = grid_gdf[["i", "j", "geometry"]].copy()

    # -------------------------
    # Intersect polygons with grid
    # -------------------------
    inter = gpd.overlay(
        poly_long[["date", "value", "geometry"]],
        grid_gdf,
        how="intersection"
    )

    inter["inter_area"] = inter.geometry.area

    # compute total intersected area per polygon-month
    grp = inter.groupby(["date", "value"], as_index=False)["inter_area"].sum()
    grp = grp.rename(columns={"inter_area": "total_area"})
    inter = inter.merge(grp, on=["date", "value"], how="left")

    inter["area_weight"] = inter["inter_area"] / inter["total_area"]

    # -------------------------
    # Convert to m3/day
    # -------------------------
    days = inter["date"].dt.days_in_month

    if value_units.lower() == "ft/day":
        q_m3d_poly = inter["value"] * 164**2 
    else:
        raise ValueError("Unsupported units")

    inter["q_m3d"] = q_m3d_poly * inter["area_weight"]

    # -------------------------
    # Aggregate to cell-month
    # -------------------------
    cell_month = (
        inter.groupby(["date", "i", "j"], as_index=False)["q_m3d"]
        .sum()
    )

    # -------------------------
    # Map date → Upper model stress period
    # -------------------------
    per_index = pd.date_range(model_start, periods=nper, freq="MS")
    per_map = pd.DataFrame({
        "date": per_index,
        "per": np.arange(nper)
    })

    cell_month = cell_month.merge(per_map, on="date", how="left")

    # -------------------------
    # Build WEL long table
    # -------------------------
    wel_long = cell_month.copy()
    wel_long["k"] = layer
    wel_long = wel_long.rename(columns={"q_m3d": "q"})
    wel_long = wel_long[["per", "k", "i", "j", "q", "date"]]
    wel_long = wel_long.sort_values(["per", "i", "j"]).reset_index(drop=True)
    
    noblecreek_mask = wel_long[['i','j']].apply(tuple, axis=1).isin(noblecreek_rc)
    
    noblecreek = wel_long[noblecreek_mask]
    wel_for_upper = wel_long[~noblecreek_mask]    

    # -------------------------
    # QC summary
    # -------------------------
    summary = (
        wel_long.groupby("date", as_index=False)["q"]
        .sum()
        .rename(columns={"q": "total_q_m3d"})
    )
    summary["af_per_month"] = (
        summary["total_q_m3d"]
        * summary["date"].dt.days_in_month
        / 1233.48184
    )

    return wel_long,noblecreek, wel_for_upper,summary
    
    
def build_upper_beaumont_boundary_flux_wel(
    boundary_csv: Path = beaumont_dir / "Boundary_Fluxes.csv",
    boundary_shp_dir: Path = beaumont_dir / "zone budget boundary groups",
    upper_model_ws: Path = Path('models/calibration/2021 calibrated model/upper'),
    lower_model_ws: Path = Path('models/calibration/2021 calibrated model/lower'),
    beaumont_start: str = "1978-01-01",
    model_start: str = "1970-01-01",
):
    """
    Build SGP Upper Model WEL inputs from Beaumont boundary flux output.

    Uses:
        'Net To SGP' column (ft3/day)

    Returns:
        wel_long  -> (per, k, i, j, q, zone_group, date)
        summary   -> monthly totals by zone
    """

    # -------------------------------------------------
    # Load + Clean Boundary CSV
    # -------------------------------------------------
    df = pd.read_csv(boundary_csv, skiprows=1)

    # Drop artifact row
    df = df.loc[df["Stress Period"].notna()].copy()
    df["Stress Period"] = df["Stress Period"].astype(int)

    # Clean Net To SGP column
    if "Net To SGP" not in df.columns:
        raise ValueError("Column 'Net To SGP' not found in CSV.")

    df["Net To SGP"] = (
        df["Net To SGP"]
        .astype(str)
        .str.replace("E+", "e", regex=False)
        .astype(float)
    )

    # -------------------------------------------------
    # Extract zone group + layer
    # -------------------------------------------------
    df["zone_full"] = df["INTERA\nZone Name"]

    df["layer"] = (
        df["zone_full"]
        .str.extract(r"Layer(\d+)")
        .astype(int)
    )

    df["zone_group"] = (
        df["zone_full"]
        .str.replace(r"_Layer\d+", "", regex=True)
    )

    # -------------------------------------------------
    # Map Stress Period → Date
    # -------------------------------------------------
    beaumont_start = pd.to_datetime(beaumont_start)

    df["date"] = [
        beaumont_start + pd.DateOffset(months=sp - 1)
        for sp in df["Stress Period"]
    ]

    # Keep only relevant boundary groups
    boundary_groups = [
        "northwestern_boundary",
        "northern_boundary",
        "southern_boundary",
        "southwestern_boundary",
    ]

    df = df.loc[df["zone_group"].isin(boundary_groups)].copy()

    # -------------------------------------------------
    # Load Grids
    # -------------------------------------------------
    upper_model = load_model_structure(upper_model_ws)
    lower_model = load_model_structure(lower_model_ws)

    nper = len(
        pd.date_range(model_start, "2025-10-01",freq="MS")
    )

    upper_grid = SpatialBuilder(upper_model, crs=MAIN_CRS).grid_gdf.copy()
    lower_grid = SpatialBuilder(lower_model, crs=MAIN_CRS).grid_gdf.copy()

    upper_grid = upper_grid.rename(columns={"row": "i", "col": "j"})
    lower_grid = lower_grid.rename(columns={"row": "i", "col": "j"})

    upper_grid = upper_grid[["i", "j", "geometry"]]
    lower_grid = lower_grid[["i", "j", "geometry"]]

    # -------------------------------------------------
    # Precompute Intersecting Cells (Upper + Lower)
    # -------------------------------------------------
    boundary_cells_upper = {}
    boundary_cells_lower = {}

    for zone in boundary_groups:

        shp_path = Path(boundary_shp_dir) / f"{zone}_cells.shp"

        zone_gdf = gpd.read_file(shp_path).to_crs(MAIN_CRS)

        inter_upper = gpd.overlay(zone_gdf, upper_grid, how="intersection")
        inter_lower = gpd.overlay(zone_gdf, lower_grid, how="intersection")

        boundary_cells_upper[zone] = (
            inter_upper[["i", "j"]].drop_duplicates().reset_index(drop=True)
        )

        boundary_cells_lower[zone] = (
            inter_lower[["i", "j"]].drop_duplicates().reset_index(drop=True)
        )

    # -------------------------------------------------
    # Build WEL records
    # -------------------------------------------------
    upper_records = []
    lower_records = []

    for _, row in df.iterrows():

        zone = row["zone_group"]
        layer_b = row["layer"]
        date = row["date"]
        q_ft3d = row["Net To SGP"]

        q_m3d = q_ft3d * FT3_TO_M3

        # Beaumont 1–3 → Upper Layer 1
        if layer_b in [1, 2, 3]:

            cells = boundary_cells_upper.get(zone)
            if cells is None or cells.empty:
                continue

            q_cell = q_m3d / len(cells)

            for _, cell in cells.iterrows():
                upper_records.append({
                    "date": date,
                    "zone_group": zone,
                    "k": 0,
                    "i": int(cell["i"]),
                    "j": int(cell["j"]),
                    "q": q_cell
                })

        # Beaumont 4 → Lower Layer 1
        elif layer_b == 4:

            cells = boundary_cells_lower.get(zone)
            if cells is None or cells.empty:
                continue

            q_cell = q_m3d / len(cells)

            for _, cell in cells.iterrows():
                lower_records.append({
                    "date": date,
                    "zone_group": zone,
                    "k": 0,
                    "i": int(cell["i"]),
                    "j": int(cell["j"]),
                    "q": q_cell
                })

    upper_wel = pd.DataFrame(upper_records)
    lower_wel = pd.DataFrame(lower_records)

    # -------------------------------------------------
    # Map date → stress period
    # -------------------------------------------------
    upper_per_index = pd.date_range(model_start, periods=nper, freq="MS")
    lower_per_index = pd.date_range(model_start, periods=nper, freq="MS")

    upper_map = pd.DataFrame({"date": upper_per_index, "per": np.arange(nper)})
    lower_map = pd.DataFrame({"date": lower_per_index, "per": np.arange(nper)})

    upper_wel = upper_wel.merge(upper_map, on="date", how="left")
    lower_wel = lower_wel.merge(lower_map, on="date", how="left")

    upper_wel = upper_wel[["per", "k", "i", "j", "q", "zone_group", "date"]]
    lower_wel = lower_wel[["per", "k", "i", "j", "q", "zone_group", "date"]]

    # -------------------------------------------------
    # QC Summary
    # -------------------------------------------------
    summary = (
        pd.concat([upper_wel, lower_wel])
        .groupby(["date", "zone_group"], as_index=False)["q"]
        .sum()
    )

    summary["total_ft3d"] = summary["q"] / FT3_TO_M3
    summary["total_afd"] = summary["total_ft3d"] / 43560

    return upper_wel.sort_values(["per", "zone_group"]), \
           lower_wel.sort_values(["per", "zone_group"]), \
           summary.sort_values(["date", "zone_group"])
           

def compare_beaumont_underflows( 
                                boundary_csv: Path,
                                upper_model_ws: Path,
                                lower_model_ws: Path,
                                beaumont_start: str = "1978-01-01",
                                model_start: str = "1970-01-01",):
    # -------------------------------------------------
    # Load + Clean Boundary CSV
    # -------------------------------------------------
    df = pd.read_csv(boundary_csv, skiprows=1)

    # Drop artifact row
    df = df.loc[df["Stress Period"].notna()].copy()
    df["Stress Period"] = df["Stress Period"].astype(int)

    # Clean Net To SGP column
    if "Net To SGP" not in df.columns:
        raise ValueError("Column 'Net To SGP' not found in CSV.")

    df["Net To SGP"] = (
        df["Net To SGP"]
        .astype(str)
        .str.replace("E+", "e", regex=False)
        .astype(float)
    )

    # -------------------------------------------------
    # Extract zone group + layer
    # -------------------------------------------------
    df["zone_full"] = df["INTERA\nZone Name"]

    df["layer"] = (
        df["zone_full"]
        .str.extract(r"Layer(\d+)")
        .astype(int)
    )

    df["zone_group"] = (
        df["zone_full"]
        .str.replace(r"_Layer\d+", "", regex=True)
    )

    # -------------------------------------------------
    # Map Stress Period → Date
    # -------------------------------------------------
    beaumont_start = pd.to_datetime(beaumont_start)

    df["date"] = [
        beaumont_start + pd.DateOffset(months=sp - 1)
        for sp in df["Stress Period"]
    ]

    # Keep only relevant boundary groups
    boundary_groups = [
        "northwestern_boundary",
        "northern_boundary",
        "southern_boundary",
        "southwestern_boundary",
    ]

    df = df.loc[df["zone_group"].isin(boundary_groups)].copy()
    df.set_index("date", inplace=True)
    df['Net To SGP'] = df['Net To SGP'] * FT3_TO_M3
    upper_df = df.loc[df.layer.isin([1,2,3]),'Net To SGP'].resample('ME').sum()
    lower_df = df.loc[df.layer.isin([4]),'Net To SGP'].resample('ME').sum()
    upper_df *= upper_df.index.day * M3_TO_AF
    lower_df *= lower_df.index.day * M3_TO_AF

    # -------------------------------------------------
    # Load Underflows from WEL data
    # -------------------------------------------------
    upper_wel = PumpingBuilder(upper_model_ws, MAIN_CRS).well_data._df
    lower_wel = PumpingBuilder(lower_model_ws, MAIN_CRS).well_data._df
    
    
    upper_underflows = upper_wel.loc[upper_wel.tag=="Underflows"]
    lower_underflows = lower_wel.loc[lower_wel.tag=="Underflows"]
    upper_underflows = upper_underflows['flux'].resample('ME').sum() 
    lower_underflows = lower_underflows['flux'].resample('ME').sum() 
    upper_underflows *= upper_underflows.index.days_in_month * M3_TO_AF
    lower_underflows *= lower_underflows.index.days_in_month * M3_TO_AF
    
    
    fig,(uax,lax) = plt.subplots(2,1,figsize=(11,8.5))
    for ax,name,new_series,old_series in zip([uax,lax],
                                             ['upper','lower'],
                                             [upper_df,lower_df],
                                             [upper_underflows,lower_underflows]):
        ax.plot(new_series.index, new_series.values, 
                label='new')
        ax.plot(old_series.index, old_series.values, 
                label='old')
        ax.legend()
        ax.grid(True)
        ax.set_title(name + " model underflows")
        ax.set_ylabel('AF/month')
    fig.tight_layout()
    
    
    fig,(uax,lax) = plt.subplots(2,1,figsize=(11,8.5))
    for ax,name,new_series,old_series in zip([uax,lax],
                                             ['upper','lower'],
                                             [upper_df,lower_df],
                                             [upper_underflows,lower_underflows]):
        new_yearly = new_series.resample('Y').sum()
        old_yearly = old_series.resample('Y').sum()
        ax.plot(new_yearly.index, new_yearly.values, 
                label='new')
        ax.plot(old_yearly.index, old_yearly.values, 
                label='old')
        ax.legend()
        ax.grid(True)
        ax.set_title(name + " model underflows")
        ax.set_ylabel('AF/year')
    fig.tight_layout()
    
    upper_underflows.name = "old upper"
    lower_underflows.name = "old lower"
    upper_df.name = "new upper"
    lower_df.name = "new lower"
    
    pd.concat([upper_underflows, upper_df, lower_underflows, lower_df], axis=1).dropna().to_excel('Underflows Update Comparison.xlsx')
    
    
    
def compare_beaumont_underflows_per_zone( 
                                boundary_csv: Path=beaumont_dir / "Boundary_Fluxes.csv",
                                upper_model_ws: Path = Path('models/calibration/2021 calibrated model') / "upper",
                                lower_model_ws: Path = Path('models/calibration/2021 calibrated model') / 'lower',
                                beaumont_start: str = "1978-01-01",
                                model_start: str = "1970-01-01",):
    # -------------------------------------------------
    # Load + Clean Boundary CSV
    # -------------------------------------------------
    df = pd.read_csv(boundary_csv, skiprows=1)

    # Drop artifact row
    df = df.loc[df["Stress Period"].notna()].copy()
    df["Stress Period"] = df["Stress Period"].astype(int)

    # Clean Net To SGP column
    if "Net To SGP" not in df.columns:
        raise ValueError("Column 'Net To SGP' not found in CSV.")

    df["Net To SGP"] = (
        df["Net To SGP"]
        .astype(str)
        .str.replace("E+", "e", regex=False)
        .astype(float)
    )

    # -------------------------------------------------
    # Extract zone group + layer
    # -------------------------------------------------
    df["zone_full"] = df["INTERA\nZone Name"]

    df["layer"] = (
        df["zone_full"]
        .str.extract(r"Layer(\d+)")
        .astype(int)
    )

    df["zone_group"] = (
        df["zone_full"]
        .str.replace(r"_Layer\d+", "", regex=True)
    )

    # -------------------------------------------------
    # Map Stress Period → Date
    # -------------------------------------------------
    beaumont_start = pd.to_datetime(beaumont_start)

    df["date"] = [
        beaumont_start + pd.DateOffset(months=sp - 1)
        for sp in df["Stress Period"]
    ]

    # Keep only relevant boundary groups
    boundary_groups = [
        "northwestern_boundary",
        "northern_boundary",
        "southern_boundary",
        "southwestern_boundary",
    ]

    df = df.loc[df["zone_group"].isin(boundary_groups)].copy()
    df.set_index("date", inplace=True)
    df['Net To SGP'] = df['Net To SGP'] * FT3_TO_M3
    df.loc[df.layer.isin([1,2,3,]),'model'] = "upper"
    df.loc[df.layer.isin([4]),'model'] = "lower"
    
    df = df[["Net To SGP", "zone_group", "model"]]
    df.rename(
        columns={"Net To SGP" : "New Underflow"}, 
        inplace=True
    )
    
    
    
    old_df = pd.DataFrame()
    old_bndry_dir = Path("../Data/legacy/wel/incidental recharge scripts/Underflows")
    for group,oldname in zip(
        boundary_groups, 
        ["NorthWest", "NorthBdy","South","SouthWest"]
    ):
        fpaths = old_bndry_dir.glob( f"UnderFlows_{oldname}_*.xlsx")
        for fpath in fpaths:
            layer = int(fpath.name.split('_')[-1].split('.')[0].split('er')[1])
            temp = pd.read_excel(
                fpath,
                sheet_name="Sheet1",
                index_col=0, parse_dates=True
            )#['Net (acre-feet)']
            temp['model'] = "upper" if layer==1 else "lower"
            temp['zone_group'] = group
            temp.drop(columns=['Net (acre-feet)'], inplace=True)
            
            old_df = pd.concat([old_df,temp])
    
    old_df.rename(
        columns={"Q (m3/day)" : "Old Underflow"}, 
        inplace=True
    )
    
    # df['New Underflow'] *= df.index.day * M3_TO_AF
    # old_df['Old Underflow'] *= old_df.index.day * M3_TO_AF
    
    
    for m in ["upper","lower"]:
        fig,axes = plt.subplots(
            2, 2, figsize=(12,12), sharex=True
        )
        fig.suptitle("{} model underflows from Beaumont->SGP by zone".format(m),
                     fontsize=22)
        
        for ax, zg in zip(axes.flatten(), boundary_groups):
            
            new = df.loc[
                (df.zone_group==zg) & (df.model==m), 'New Underflow'
            ]
            old = old_df.loc[
                (old_df.zone_group==zg) & (old_df.model==m), 'Old Underflow'
            ]
            
            new = new.resample('ME').sum()
            old = old.resample('ME').sum()
            
            new *= new.index.day * M3_TO_AF
            old *= old.index.day * M3_TO_AF
            
            ax.plot(
                new.index, new.values,
                label="new"
            )
            ax.plot(
                old.index, old.values,
                label="old"
            )
            
            ax.grid(True)
            ax.set_ylabel('AF/month')
            ax.set_title(f"{zg.split('_')[0]}", fontsize=18)
            
            ax.set_xlim(
                pd.to_datetime("1977-01-01"),
                pd.to_datetime("2022-12-31")
            )
            if zg == boundary_groups[0]:
                ax.legend()
        fig.tight_layout()
        fig.savefig(
            Path('water budget/underflows {} monthly comparison by zone.png'.format(m))
        )
        
        
    for m in ["upper","lower"]:
        fig,axes = plt.subplots(
            2, 2, figsize=(12,12), sharex=True
        )
        fig.suptitle("annual {} model underflows from Beaumont->SGP by zone".format(m),
                     fontsize=22)
        
        for ax, zg in zip(axes.flatten(), boundary_groups):
            
            new = df.loc[
                (df.zone_group==zg) & (df.model==m), "New Underflow"
            ]
            
            old = old_df.loc[
                (old_df.zone_group==zg) & (old_df.model==m), "Old Underflow"
            ]
            
            new = new.resample('ME').sum()
            old = old.resample('ME').sum()
            
            new *= new.index.day * M3_TO_AF
            old *= old.index.day * M3_TO_AF
            
            old = old.resample('Y').sum()
            new = new.resample('Y').sum()
            
            ax.plot(
                new.index, new.values,
                label="new"
            )
            ax.plot(
                old.index, old.values,
                label="old"
            )
            
            ax.grid(True)
            ax.set_ylabel('AF/year')
            ax.set_title(f"{zg.split('_')[0]}", fontsize=18)
            
            ax.set_xlim(
                pd.to_datetime("1977-01-01"),
                pd.to_datetime("2022-12-31")
            )
            if zg == boundary_groups[0]:
                ax.legend()
        fig.tight_layout()
        fig.savefig(
            Path('water budget/underflows {} annual comparison by zone.png'.format(m))
        )
                