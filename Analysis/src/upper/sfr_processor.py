from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

MAIN_CRS = "epsg:26911"
INFIL_CRS = "epsg:32611"
from src.get import load_model_structure
from src.spatial_utils import SpatialBuilder
from infil.infil_processor import (
    find_daily_file, InfilDailyProcessor
)


@dataclass
class SFRFormatSpec:
    reach_skiprows: int = 2
    reach_nrows: int = 2107
    reach_comment: str = "*"

    first_sp_nseg: int = 193
    first_sp_has_xsec_lines: bool = True
    subsequent_sp_count: int = 1200
    subsequent_sp_first_line_is_segcount: bool = True

    @property
    def seg_header_skip_lines(self):
        return self.reach_skiprows + self.reach_nrows



def make_sfr_shapefile(
    model_workspace = Path('models/calibration/2021 calibrated model/upper'),
    outname=Path("gis/shp/uppermodel/upper_sfr_reaches.shp")
    ):
    
    outname.parent.mkdir(exist_ok=True)
    
    # -----------------------------
    # Load model
    # -----------------------------
    upper_model = load_model_structure(
        model_workspace=model_workspace
    )

    # -----------------------------
    # Build grid GeoDataFrame
    # -----------------------------
    grid_builder = SpatialBuilder(
        upper_model,
        crs=MAIN_CRS
    )
    grid_gdf = grid_builder._build_grid_gdf()

    # Ensure Row/Col fields exist
    if "row" not in grid_gdf.columns:
        grid_gdf["row"] = grid_gdf["i"]
    if "col" not in grid_gdf.columns:
        grid_gdf["col"] = grid_gdf["j"]
    
    sfrfile = next(model_workspace.glob('*.sfr'))
    nreach=2107
    skiprows=8
    
    # -----------------------------
    # 2. Read SFR reach data manually
    # -----------------------------
    reach_df = pd.read_csv(
        sfrfile,
        skiprows=skiprows,
        nrows=nreach,
        comment="*",
        header=None,
        sep='\t'
    )

    reach_df.columns = [
        "Lay", "Row", "Col",
        "SegNo", "IREACH", "ReachLEN",
        "StrBedTopElev", "StrBedSlope",
        "StrBedThk", "StrBedVk",
        "SatWaterContent", "IniWaterContent",
        "Epsilon", "UnsatZoneVerK"
    ]

    # Convert to zero-based indexing
    reach_df["row"] = reach_df["Row"] - 1
    reach_df["col"] = reach_df["Col"] - 1
    
    # -----------------------------
    # 3. Merge with grid polygons
    # -----------------------------
    sfr_gdf = grid_gdf.merge(
        reach_df,
        on=["row", "col"],
        how="inner"
    )

    # -----------------------------
    # 4. Save reach-level shapefile
    # -----------------------------
    sfr_gdf.to_file(outname)

    print(f"Reach shapefile written to:\n{outname}")

    # -----------------------------
    # 5. Dissolve to segment-level shapefile
    # -----------------------------
    segment_gdf = sfr_gdf.dissolve(by="SegNo")
    segment_out = outname.parent / "upper_SFR_segments.shp"
    segment_gdf.to_file(segment_out)

    print(f"Segment shapefile written to:\n{segment_out}")

    return sfr_gdf




def read_sfr_reaches(
    sfr_path: Path,
    spec: SFRFormatSpec,
) -> pd.DataFrame:
    """
    Reads the reach table portion of the SFR text file (fixed table).
    """
    sfr_path = Path(sfr_path)

    df = pd.read_csv(
        sfr_path,
        skiprows=spec.reach_skiprows,
        nrows=spec.reach_nrows,
        comment=spec.reach_comment,
        header=None,
        sep='\t'
    )

    df.columns = [
        "Lay", "Row", "Col", "SegNo", "IREACH", "ReachLEN",
        "StrBedTopElev", "StrBedSlope", "StrBedThk", "StrBedVk",
        "SatWaterContent", "IniWaterContent", "Epsilon", "UnsatZoneVerK"
    ]

    # Add 0-based row/col for merging to your grid polygons later
    df["row0"] = df["Row"] - 1
    df["col0"] = df["Col"] - 1

    return df

def read_sfr_segment_timeseries(sfr_path: Path, spec: SFRFormatSpec):

    with open(sfr_path) as f:
        lines = f.readlines()

    start = spec.reach_skiprows + spec.reach_nrows
    i = start

    stress_period = 0
    records = []

    while i < len(lines):

        # Read segment count
        header = lines[i].strip()
        if not header:
            break

        parts = header.split(",")
        nseg = int(parts[0])
        stress_period += 1
        i += 1

        for _ in range(nseg):

            seg_line = lines[i].strip()
            seg_parts = [float(x) for x in seg_line.split(",")]

            segno = int(seg_parts[0])
            outseg = int(seg_parts[2])
            flow = seg_parts[4]

            records.append({
                "stress_period": stress_period,
                "segment": segno,
                "outseg": outseg,
                "flow": flow
            })

            i += 1

            # SP1 has xsection lines
            if stress_period == 1 and spec.first_sp_has_xsec_lines:
                i += 2  # skip width & depth lines

    return pd.DataFrame(records)


def sfr_inflows_by_segment(seg_ts: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience: tidy table of inflow by (stress_period, segment).
    """
    return (
        seg_ts[["stress_period", "segment", "flow"]]
        .rename(columns={
            "stress_period": "SP",
            "segment": "NSEG",
            "flow": "INFLOWRATE"
        })
        .copy()
    )
    
def plot_segment_inflow(seg_ts: pd.DataFrame, segno: int, ax=None):

    import matplotlib.pyplot as plt

    if segno not in seg_ts["segment"].unique():
        raise ValueError(f"Segment {segno} not found in seg_ts")

    d = (
        seg_ts
        .loc[seg_ts["segment"] == segno]
        .sort_values("stress_period")
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(d["stress_period"], d["flow"])
    ax.set_title(f"SFR Segment {segno} inflow")
    ax.set_xlabel("Stress Period")
    ax.set_ylabel("Flow")
    ax.grid(True)

    return ax

def plot_multiple_segment_inflows(seg_ts: pd.DataFrame, segnos, ax=None):

    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))

    for segno in segnos:
        d = (
            seg_ts
            .loc[seg_ts["segment"] == segno]
            .sort_values("stress_period")
        )
        ax.plot(d["stress_period"], d["flow"], label=f"Seg {segno}")

    ax.set_xlabel("Stress Period")
    ax.set_ylabel("Flow")
    ax.set_title("SFR Segment Inflows")
    ax.legend()
    ax.grid(True)

    return ax

def export_sfr_inflow_table(
    sfr_path: Path,
    output_csv: Path,
    spec: SFRFormatSpec = SFRFormatSpec()
):
    """
    Creates a CSV table of:
        stress_period
        segment
        row
        col
        flow

    Row/col correspond to headwater reach (IREACH == 1).
    """

    sfr_path = Path(sfr_path)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # 1. Read reach table
    # -------------------------
    reach_df = read_sfr_reaches(sfr_path, spec)

    # headwater reach only
    headwaters = (
        reach_df
        .loc[reach_df["IREACH"] == 1]
        [["SegNo", "row0", "col0"]]
        .rename(columns={
            "SegNo": "segment",
            "row0": "row",
            "col0": "col"
        })
    )

    # -------------------------
    # 2. Read segment time series
    # -------------------------
    seg_ts = read_sfr_segment_timeseries(sfr_path, spec)

    # -------------------------
    # 3. Merge
    # -------------------------
    merged = seg_ts.merge(
        headwaters,
        on="segment",
        how="left"
    )

    # reorder
    merged = merged[[
        "stress_period",
        "segment",
        "row",
        "col",
        "flow"
    ]].sort_values(["stress_period", "segment"])

    # -------------------------
    # 4. Write CSV
    # -------------------------
    merged.to_csv(output_csv, index=False)

    print(f"Wrote SFR inflow table to:\n{output_csv}")

    return merged


def build_sfr_segment_geodataframe(sfr_path, upper_model_ws, spec):

    # read reaches
    reach_df = read_sfr_reaches(sfr_path, spec)

    # load grid
    model = load_model_structure(upper_model_ws)
    grid = SpatialBuilder(model, crs=MAIN_CRS)

    grid_gdf = grid.grid_gdf.copy()
    grid_gdf["row0"] = grid_gdf["row"]
    grid_gdf["col0"] = grid_gdf["col"]

    # join reaches to grid cells
    reach_gdf = reach_df.merge(
        grid_gdf,
        on=["row0", "col0"],
        how="left"
    )

    return gpd.GeoDataFrame(reach_gdf, geometry="geometry", crs=grid_gdf.crs)

def read_all_runoff_monthly(infil_root, start, end):

    basins = ["stc", "ptc", "sgr"]

    all_monthly = []

    for b in basins:
        f = find_daily_file(infil_root, b, "runoff")

        p = InfilDailyProcessor(f)
        p.read()
        monthly = p.monthly_node_mm_fast()

        # p.read()
        # p.to_long_timeseries()

        # monthly = p.monthly()

        monthly = monthly[
            (monthly["date"] >= pd.to_datetime(start)) &
            (monthly["date"] <= pd.to_datetime(end))
        ]

        all_monthly.append(monthly)

    return pd.concat(all_monthly, ignore_index=True)

def map_runoff_to_segments(runoff_monthly, sfr_reach_gdf):

    # Convert runoff to GeoDataFrame
    runoff_gdf = gpd.GeoDataFrame(
        runoff_monthly,
        geometry=gpd.points_from_xy(
            runoff_monthly.easting,
            runoff_monthly.northing
        ),
        crs=INFIL_CRS
    )

    # spatial join
    joined = gpd.sjoin(
        runoff_gdf,
        sfr_reach_gdf[["SegNo", "geometry"]],
        how="inner",
        predicate="within"
    )

    # aggregate by segment + date
    # Use mean (not sum) because 'value' is in mm (depth, intensive).
    # Multiple INFIL cells map to each SFR segment; averaging preserves
    # the physical rate, which convert_to_m3d() then scales by cell area.
    seg_ts = (
        joined
        .groupby(["SegNo", "date"])["value"]
        .mean()
        .reset_index()
        .rename(columns={
            "SegNo": "segment",
            "value": "runoff_raw_mm"
        })
    )
    
    return seg_ts

def animate_log_sfr_inflows(
    df,
    sfr_reach_gdf,
    output_file,
    start_date=None,
    end_date=None,
    eps=1e-6
):
    import matplotlib.animation as animation
    
    """
    Animate log10(total_m3d) by segment with fixed color scale.
    """

    df = df.copy()

    # optional window
    if start_date:
        df = df[df["date"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["date"] <= pd.to_datetime(end_date)]

    df["log_flow"] = np.log10(df["total_m3d"] + eps)

    dates = sorted(df["date"].unique())

    # compute global limits
    vmin = df["log_flow"].quantile(0.02)
    vmax = df["log_flow"].quantile(0.98)

    fig, ax = plt.subplots(figsize=(8, 6))

    def update(frame_idx):

        ax.clear()

        current_date = dates[frame_idx]

        sub = df[df["date"] == current_date]

        gdf = sfr_reach_gdf.merge(
            sub[["segment", "log_flow"]],
            left_on="SegNo",
            right_on="segment",
            how="left"
        )

        gdf.plot(
            column="log_flow",
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            legend=True
        )

        ax.set_title(f"Log10 SFR Inflow (m³/day)\n{current_date.date()}")
        ax.set_xlabel("Easting")
        ax.set_ylabel("Northing")

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(dates),
        interval=200
    )

    ani.save(output_file, writer="pillow")
    plt.close(fig)

    print(f"Wrote animation: {output_file}")


def apply_36mo_backward_average(seg_ts):

    seg_ts = seg_ts.sort_values(["segment", "date"])

    seg_ts["baseflow_mm"] = (
        seg_ts
        .groupby("segment")["runoff_raw_mm"]
        .transform(
            lambda x: x.rolling(
                window=36,
                min_periods=1
            ).mean()
        )
    )

    seg_ts["direct_runoff_mm"] = (
        seg_ts["runoff_raw_mm"] + seg_ts["baseflow_mm"]
    )

    return seg_ts

def convert_to_m3d(seg_ts):

    cellsize = 150
    area = cellsize**2

    seg_ts["baseflow_m3d"] = (
        seg_ts["baseflow_mm"] / 1000.0 * area
    )

    seg_ts["runoff_raw_m3d"] = (
        seg_ts["runoff_raw_mm"] / 1000.0 * area
    )

    seg_ts["total_m3d"] = seg_ts["baseflow_m3d"] + seg_ts["runoff_raw_m3d"]

    return seg_ts



def plot_segment_inflow_qc(df, segment):

    d = df[df["segment"] == segment].sort_values("date")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(d["date"], d["runoff_raw_m3d"], label="Raw Runoff")
    ax.plot(d["date"], d["baseflow_m3d"], label="36-mo Baseflow")
    ax.plot(d["date"], d["total_m3d"], label="Total (Applied to SFR)", linestyle="--")

    ax.set_title(f"SFR Segment {segment} Inflow QC")
    ax.set_xlabel("Date")
    ax.set_ylabel("Flow (m3/day)")
    ax.set_yscale("log")
    ax.grid(True)
    ax.legend()

    return fig

def export_segment_qc_pdf(df, output_file):

    segments = sorted(df["segment"].unique())

    with PdfPages(output_file) as pdf:

        for seg in segments:
            fig = plot_segment_inflow_qc(df, seg)
            pdf.savefig(fig)
            plt.close(fig)

    print(f"Wrote QC PDF: {output_file}")

def plot_mean_inflow_by_segment(df):

    mean_flows = (
        df.groupby("segment")["total_m3d"]
        .mean()
        .sort_values()
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(mean_flows.index.astype(str), mean_flows.values)

    ax.set_title("Mean SFR Inflow by Segment")
    ax.set_xlabel("Segment")
    ax.set_ylabel("Mean Flow (m3/day)")
    ax.grid(True, axis="y")

    return fig

def plot_spatial_mean_inflow(df, sfr_reach_gdf):

    mean_flows = (
        df.groupby("segment")["total_m3d"]
        .mean()
        .reset_index()
    )

    mean_flows.loc[mean_flows['total_m3d']==0,'total_m3d'] = 1e-1
    mean_flows['log_total_m3d'] = np.log10(mean_flows['total_m3d'])
    gdf = sfr_reach_gdf.merge(
        mean_flows,
        left_on="SegNo",
        right_on="segment",
        how="left"
    )

    fig, (ax1,ax2) = plt.subplots(2,1,figsize=(8, 6), sharex=True)

    gdf.plot(
        column="total_m3d",
        ax=ax1,
        legend=True
    )

    ax1.set_title("Mean Inflow by Segment")
    # ax1.set_xlabel("Easting")
    ax1.set_ylabel("Northing")
    
    gdf.plot(
        column="log_total_m3d",
        ax=ax2,
        legend=True
    )

    ax2.set_title("Log Mean Inflow by Segment")
    ax2.set_xlabel("Easting")
    ax2.set_ylabel("Northing")

    return fig




def build_infil_sfr_workflow(
    infil_root,
    sfr_path,
    upper_model_ws,
    start,
    end,
    output_csv
):

    spec = SFRFormatSpec()

    print("Building SFR geometry...")
    sfr_reach_gdf = build_sfr_segment_geodataframe(
        sfr_path,
        upper_model_ws,
        spec
    )

    print("Reading INFIL runoff...")
    runoff_monthly = read_all_runoff_monthly(
        infil_root,
        start,
        end
    )

    print("Mapping runoff to segments...")
    seg_ts = map_runoff_to_segments(
        runoff_monthly,
        sfr_reach_gdf
    )

    print("Applying 36-month smoothing...")
    seg_ts = apply_36mo_backward_average(seg_ts)

    print("Converting to m3/day...")
    seg_ts = convert_to_m3d(
        seg_ts
    )

    seg_ts.to_csv(output_csv, index=False)

    print(f"Wrote:\n{output_csv}")

    return seg_ts, sfr_reach_gdf

def plot_sfr_QC(seg_ts, sfr_reach_gdf, start, end):
    output_dir = Path('models/infil/outputs')
    
    fig = plot_spatial_mean_inflow(seg_ts, sfr_reach_gdf)
    fig.savefig(
        output_dir / "log_average_sfr_inflows.png"
    )
    
    export_segment_qc_pdf(
        seg_ts, 
        output_dir / "sfr_inflows_by_segment.pdf"
    )
    
    animate_log_sfr_inflows(
        seg_ts,
        sfr_reach_gdf,
        output_dir / 'log_sfr_inflows_animation.gif',
        start_date=start,
        end_date=end,
        eps=1e-6
    )
    
def sfr_inflows_development_workflow(
    infil_root=Path('models/infil/extended model'),
    sfr_path=None,
    upper_model_ws=Path('models/calibration/2021 calibrated model/upper'),
    start="1968-01-01",
    end="2025-10-01",
    output_dir = Path('models/infil/outputs')
): 
    if sfr_path is None: 
        sfr_path = next(upper_model_ws.glob('*.sfr'))
    
    seg_ts, sfr_reach_gdf = build_infil_sfr_workflow(
        infil_root=infil_root,
        sfr_path=sfr_path,
        upper_model_ws=upper_model_ws, 
        start=start, 
        end=end, 
        output_csv = output_dir / "sfr_inflows_by_segment.csv"
    )
    
    # plot_sfr_QC(
    #     seg_ts,
    #     sfr_reach_gdf,
    #     start,
    #     end
    # )
    
    return seg_ts
    
def check_sfr_inflows(new_seg_ts, sfr_path, spec):
    seg_ts = read_sfr_segment_timeseries(sfr_path, spec)
    
    