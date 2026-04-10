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
                

# ======================================================================
# Zone budget per-layer processing (March 2026 data delivery)
# ======================================================================

# Zone mapping from Figure_1_Zonebudget_Zones.pdf
# Each tuple is (from_zone, to_zone): flow FROM beaumont side TO SGP side
BOUNDARY_ZONE_MAP = {
    "northern_boundary":      (2, 1),
    "northwestern_boundary":  (4, 3),
    "southwestern_boundary":  (8, 7),
    "southern_boundary":      (6, 5),
}

new_zb_dir = Path(
    '../Data/received/2026-beaumont flows from TH'
    '/BBGM_To_INTERA_03112026/BBGM_To_INTERA_03112026'
)

def read_beaumont_zonebudget_per_layer(
    data_dir: Path = new_zb_dir,
    beaumont_start: str = "1978-01-01",
):
    """
    Read zone budget CSV files (ZB_L1..4.2.csv) and compute net boundary
    flows per layer per region.

    Zone mapping (Figure_1_Zonebudget_Zones.pdf):
        north:     zone 2 -> zone 1
        northwest: zone 4 -> zone 3
        southwest: zone 8 -> zone 7
        south:     zone 6 -> zone 5

    Returns DataFrame indexed by date with columns:
        layer, region, net_flow_ft3d, perlen, net_flow_afm
    """
    data_dir = Path(data_dir)
    beaumont_start_dt = pd.to_datetime(beaumont_start)
    frames = []

    for layer_num in range(1, 5):
        csv_path = data_dir / f"ZB_L{layer_num}.2.csv"
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip().str.upper()
        df.columns = df.columns.str.replace(r'\s+', ' ', regex=True)

        # Compute perlen from TOTIM differences
        pinfo = (
            df[['PERIOD', 'TOTIM']]
            .drop_duplicates('PERIOD')
            .sort_values('PERIOD')
            .reset_index(drop=True)
        )
        pinfo['PERLEN'] = pinfo['TOTIM'].diff().fillna(pinfo['TOTIM'].iloc[0])
        perlen_map = dict(zip(pinfo['PERIOD'].astype(int), pinfo['PERLEN']))

        for region, (from_zone, to_zone) in BOUNDARY_ZONE_MAP.items():
            from_col = f'FROM ZONE {from_zone}'
            to_col = f'TO ZONE {from_zone}'

            subset = df.loc[
                df['ZONE'] == to_zone,
                ['PERIOD', from_col, to_col]
            ].copy()
            subset.columns = ['PERIOD', 'flow_in', 'flow_out']
            subset['PERIOD'] = subset['PERIOD'].astype(int)
            subset['net_flow_ft3d'] = subset['flow_in'] - subset['flow_out']
            subset['layer'] = layer_num
            subset['region'] = region
            subset['perlen'] = subset['PERIOD'].map(perlen_map)
            subset['date'] = [
                beaumont_start_dt + pd.DateOffset(months=sp - 1)
                for sp in subset['PERIOD']
            ]
            frames.append(
                subset[['date', 'layer', 'region', 'net_flow_ft3d', 'perlen']]
            )

    result = pd.concat(frames, ignore_index=True)
    # Convert ft3/day rate to acre-feet volume for the stress period
    result['net_flow_afm'] = result['net_flow_ft3d'] * result['perlen'] / 43560
    result.set_index('date', inplace=True)
    return result


def compare_zonebudget_underflows(
    data_dir: Path = new_zb_dir,
    old_bndry_dir: Path = Path("../Data/legacy/wel/incidental recharge scripts/Underflows"),
    beaumont_start: str = "1978-01-01",
    output_dir: Path = Path('water budget'),
):
    """
    Compare new zone budget per-layer data with old (legacy) model underflows.

    'new' = zone budget from updated Beaumont model (ZB_L*.2.csv)
    'old' = legacy WEL underflow files (UnderFlows_*.xlsx)

    Produces:
    - Per-region monthly/annual comparison plots (upper and lower model)
    - Per-layer per-region breakdown plots (new data only)
    - Excel tabulation of per-layer per-region flows (AF/month, AF/year)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    boundary_groups = list(BOUNDARY_ZONE_MAP.keys())

    # ---- Read new zone budget data ----
    new_df = read_beaumont_zonebudget_per_layer(data_dir, beaumont_start)

    # ---- Read old (legacy) underflow files ----
    old_df = pd.DataFrame()
    old_name_map = {
        "northwestern_boundary": "NorthWest",
        "northern_boundary":     "NorthBdy",
        "southern_boundary":     "South",
        "southwestern_boundary": "SouthWest",
    }
    for group, oldname in old_name_map.items():
        fpaths = old_bndry_dir.glob(f"UnderFlows_{oldname}_*.xlsx")
        for fpath in fpaths:
            layer = int(fpath.name.split('_')[-1].split('.')[0].split('er')[1])
            temp = pd.read_excel(
                fpath, sheet_name="Sheet1",
                index_col=0, parse_dates=True,
            )
            temp['model'] = "upper" if layer == 1 else "lower"
            temp['zone_group'] = group
            temp.drop(columns=['Net (acre-feet)'], inplace=True)
            old_df = pd.concat([old_df, temp])

    old_df.rename(columns={"Q (m3/day)": "Old Underflow"}, inplace=True)

    # ---- Aggregate new data to upper/lower per boundary ----
    new_df['model'] = new_df['layer'].apply(
        lambda x: 'upper' if x in [1, 2, 3] else 'lower'
    )

    # ---- Helper: convert raw series to AF/month ----
    def _to_af_monthly(series, is_ft3=True):
        s = series.resample('ME').sum()
        if is_ft3:
            s *= FT3_TO_M3
        return s * s.index.day * M3_TO_AF

    # =================================================================
    # PLOT 1: Total underflows (all zones, upper+lower) monthly
    # =================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    new_af = _to_af_monthly(new_df['net_flow_ft3d'], is_ft3=True)
    old_af = _to_af_monthly(old_df['Old Underflow'], is_ft3=False)
    ax.plot(new_af.index, new_af.values, label='new')
    ax.plot(old_af.index, old_af.values, label='old')
    ax.set_title('Total Beaumont->SGP Underflows (monthly)', fontsize=16)
    ax.set_ylabel('AF/month')
    ax.grid(True)
    ax.legend()
    ax.set_xlim(pd.to_datetime("1977-01-01"), pd.to_datetime("2022-12-31"))
    fig.tight_layout()
    fig.savefig(output_dir / 'zonebudget_total_monthly.png', dpi=150)

    # =================================================================
    # PLOT 2: Total underflows (all zones, upper+lower) annual
    # =================================================================
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(new_af.resample('YE').sum().index,
            new_af.resample('YE').sum().values, label='new')
    ax.plot(old_af.resample('YE').sum().index,
            old_af.resample('YE').sum().values, label='old')
    ax.set_title('Total Beaumont->SGP Underflows (annual)', fontsize=16)
    ax.set_ylabel('AF/year')
    ax.grid(True)
    ax.legend()
    ax.set_xlim(pd.to_datetime("1977-01-01"), pd.to_datetime("2022-12-31"))
    fig.tight_layout()
    fig.savefig(output_dir / 'zonebudget_total_annual.png', dpi=150)

    # =================================================================
    # PLOTS 3-4: Per upper/lower model (all zones summed) monthly & annual
    # =================================================================
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Beaumont->SGP Underflows by Model (monthly)', fontsize=16)
    for ax, m in zip(axes, ['upper', 'lower']):
        new_s = new_df.loc[new_df['model'] == m, 'net_flow_ft3d']
        new_af = _to_af_monthly(new_s, is_ft3=True)
        old_s = old_df.loc[old_df['model'] == m, 'Old Underflow']
        old_af = _to_af_monthly(old_s, is_ft3=False)
        ax.plot(new_af.index, new_af.values, label='new')
        ax.plot(old_af.index, old_af.values, label='old')
        ax.set_title(f'{m} model', fontsize=14)
        ax.set_ylabel('AF/month')
        ax.grid(True)
        ax.legend()
        ax.set_xlim(pd.to_datetime("1977-01-01"), pd.to_datetime("2022-12-31"))
    fig.tight_layout()
    fig.savefig(output_dir / 'zonebudget_per_model_monthly.png', dpi=150)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle('Beaumont->SGP Underflows by Model (annual)', fontsize=16)
    for ax, m in zip(axes, ['upper', 'lower']):
        new_s = new_df.loc[new_df['model'] == m, 'net_flow_ft3d']
        new_af = _to_af_monthly(new_s, is_ft3=True)
        new_yr = new_af.resample('YE').sum()
        old_s = old_df.loc[old_df['model'] == m, 'Old Underflow']
        old_af = _to_af_monthly(old_s, is_ft3=False)
        old_yr = old_af.resample('YE').sum()
        ax.plot(new_yr.index, new_yr.values, label='new')
        ax.plot(old_yr.index, old_yr.values, label='old')
        ax.set_title(f'{m} model', fontsize=14)
        ax.set_ylabel('AF/year')
        ax.grid(True)
        ax.legend()
        ax.set_xlim(pd.to_datetime("1977-01-01"), pd.to_datetime("2022-12-31"))
    fig.tight_layout()
    fig.savefig(output_dir / 'zonebudget_per_model_annual.png', dpi=150)

    # =================================================================
    # PLOTS 5-6: Per zone, per upper/lower, monthly & annual
    # =================================================================
    for m in ["upper", "lower"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharex=True)
        fig.suptitle(
            f"{m} model underflows from Beaumont->SGP by zone (monthly)",
            fontsize=18,
        )
        for ax, zg in zip(axes.flatten(), boundary_groups):
            new_s = new_df.loc[
                (new_df['region'] == zg) & (new_df['model'] == m),
                'net_flow_ft3d',
            ]
            new_af = _to_af_monthly(new_s, is_ft3=True)

            old_s = old_df.loc[
                (old_df['zone_group'] == zg) & (old_df['model'] == m),
                'Old Underflow',
            ]
            old_af = _to_af_monthly(old_s, is_ft3=False)

            ax.plot(new_af.index, new_af.values, label='new')
            ax.plot(old_af.index, old_af.values, label='old')
            ax.set_title(zg.split('_')[0], fontsize=14)
            ax.set_ylabel('AF/month')
            ax.grid(True)
            ax.set_xlim(
                pd.to_datetime("1977-01-01"),
                pd.to_datetime("2022-12-31"),
            )
            if zg == boundary_groups[0]:
                ax.legend()

        fig.tight_layout()
        fig.savefig(
            output_dir / f'zonebudget_underflows_{m}_monthly_by_zone.png',
            dpi=150,
        )

    for m in ["upper", "lower"]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 12), sharex=True)
        fig.suptitle(
            f"annual {m} model underflows from Beaumont->SGP by zone",
            fontsize=18,
        )
        for ax, zg in zip(axes.flatten(), boundary_groups):
            new_s = new_df.loc[
                (new_df['region'] == zg) & (new_df['model'] == m),
                'net_flow_ft3d',
            ]
            new_af = _to_af_monthly(new_s, is_ft3=True)
            new_yr = new_af.resample('YE').sum()

            old_s = old_df.loc[
                (old_df['zone_group'] == zg) & (old_df['model'] == m),
                'Old Underflow',
            ]
            old_af = _to_af_monthly(old_s, is_ft3=False)
            old_yr = old_af.resample('YE').sum()

            ax.plot(new_yr.index, new_yr.values, label='new')
            ax.plot(old_yr.index, old_yr.values, label='old')
            ax.set_title(zg.split('_')[0], fontsize=14)
            ax.set_ylabel('AF/year')
            ax.grid(True)
            ax.set_xlim(
                pd.to_datetime("1977-01-01"),
                pd.to_datetime("2022-12-31"),
            )
            if zg == boundary_groups[0]:
                ax.legend()

        fig.tight_layout()
        fig.savefig(
            output_dir / f'zonebudget_underflows_{m}_annual_by_zone.png',
            dpi=150,
        )

    # =================================================================
    # Excel tabulation: per-layer per-region
    # =================================================================
    with pd.ExcelWriter(
        output_dir / 'zonebudget_per_layer_per_region.xlsx'
    ) as writer:
        for region in boundary_groups:
            rdata = new_df[new_df['region'] == region].copy()
            monthly = rdata.pivot_table(
                values='net_flow_afm',
                index=rdata.index,
                columns='layer',
                aggfunc='sum',
            )
            monthly.columns = [f'Layer {c}' for c in monthly.columns]
            monthly['Total'] = monthly.sum(axis=1)

            sname = region.split('_')[0]
            monthly.to_excel(writer, sheet_name=f'{sname} monthly')

            annual = monthly.resample('YE').sum()
            annual.to_excel(writer, sheet_name=f'{sname} annual')

        # Summary sheet: average annual by region and layer
        summary_records = []
        for region in boundary_groups:
            for layer_num in range(1, 5):
                layer_data = new_df.loc[
                    (new_df['region'] == region)
                    & (new_df['layer'] == layer_num),
                    'net_flow_afm',
                ]
                annual = layer_data.resample('YE').sum()
                summary_records.append({
                    'Region': region.replace('_boundary', ''),
                    'Layer': layer_num,
                    'Mean AF/yr': annual.mean(),
                    'Min AF/yr': annual.min(),
                    'Max AF/yr': annual.max(),
                })
        pd.DataFrame(summary_records).to_excel(
            writer, sheet_name='summary', index=False
        )

    return new_df
