import flopy
import numpy as np
import pandas as pd
from pathlib import Path 
import re
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import geopandas as gpd
from shapely.geometry import Point

crs = "epsg:26911"
basin_shortnames = {
    "stc": "San Timoteo Creek",
    "ptc": "Portrero Creek",
    "sgr": "San Gorgonio River"
}

from src.get import load_model_structure
from src.spatial_utils import SpatialBuilder



class InfilDailyProcessor:

    def __init__(self, filepath: Path):
        self.filepath = Path(filepath)
        self.raw = None
        self.long = None

    def read(self):
        """
        Reads INFIL .daily file.
        """

        df = pd.read_csv(
            self.filepath,
            delim_whitespace=True,
            skiprows=1,
            header=None
        )

        # Rename known metadata columns
        df = df.rename(columns={
            1: "year",
            4: "node",
            7: "easting",
            8: "northing"
        })

        self.raw = df
        return df
    
    def to_long_timeseries(self):

        if self.raw is None:
            raise ValueError("Run read() first")

        df = self.raw.copy()

        daily_cols = df.columns[9:]

        # Melt into long format
        long = df.melt(
            id_vars=["year", "node", "easting", "northing"],
            value_vars=daily_cols,
            var_name="day_index",
            value_name="value"
        )

        # Convert day index into actual date
        long["day_index"] = long["day_index"] - 9 + 1

        long["date"] = pd.to_datetime(
            long["year"].astype(str)
        ) + pd.to_timedelta(long["day_index"] - 1, unit="D")

        self.long = long
        return long
    
    def monthly(self):

        if self.long is None:
            raise ValueError("Run to_long_timeseries() first")

        return (
            self.long
            .groupby(["node", pd.Grouper(key="date", freq="M")])
            ["value"]
            .sum()
            .reset_index()
        )
    
    def monthly_node_mm_fast(self):
        """
        Compute monthly totals from INFIL wide daily file
        WITHOUT converting to long format.
        """
        df = self.raw
        meta_cols = ["year", "node", "easting", "northing"]
        daily_cols = df.columns[9:]

        years = df["year"].values

        monthly_records = []

        # Precompute day ranges for non-leap year
        month_slices = [
            (1, 31),
            (32, 59),
            (60, 90),
            (91, 120),
            (121, 151),
            (152, 181),
            (182, 212),
            (213, 243),
            (244, 273),
            (274, 304),
            (305, 334),
            (335, 365),
        ]

        for month_idx, (start_day, end_day) in enumerate(month_slices, start=1):

            # zero-based indexing in daily columns
            cols = daily_cols[start_day-1:end_day]

            month_sum = df[cols].sum(axis=1)

            dates = pd.to_datetime(
                df["year"].astype(str) + f"-{month_idx:02d}-01"
            )

            monthly_records.append(
                pd.DataFrame({
                    "node": df["node"],
                    "easting": df["easting"],
                    "northing": df["northing"],
                    "date": dates,
                    "value": month_sum
                })
            )

        return pd.concat(monthly_records, ignore_index=True)

        
    def annual(self):

        if self.long is None:
            raise ValueError("Run to_long_timeseries() first")

        return (
            self.long
            .groupby(["node", "year"])["value"]
            .sum()
            .reset_index()
        )
    
    def to_geodataframe(self, df):

        import geopandas as gpd
        from shapely.geometry import Point

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df.easting, df.northing),
            crs="epsg:26911"
        )

        return gdf
    
    def monthly_node_mm(self):
        """
        Returns node × date monthly totals in mm/month.
        """
        if self.long is None:
            raise ValueError("Run to_long_timeseries() first")

        return (
            self.long
            .groupby(["node", pd.Grouper(key="date", freq="M")])
            ["value"]
            .sum()
            .reset_index()
        )
        
    def monthly_recharge_flux_m_per_day(self):
        """
        Converts netinf4 monthly totals (mm/month) to m/day.
        """
        monthly = self.monthly_node_mm()

        monthly["days"] = monthly["date"].dt.days_in_month
        monthly["rch_m_per_day"] = (monthly["value"] / 1000.0) / monthly["days"]

        return monthly[["node", "date", "rch_m_per_day"]]
    
    def monthly_runoff_m3_per_day(self, cellsize=150.0):
        """
        Converts runoff monthly mean to m³/day.
        """
        monthly = self.monthly_node_mm()

        area = cellsize ** 2
        monthly["days"] = monthly["date"].dt.days_in_month

        # monthly total mm → monthly mean mm/day
        monthly["runoff_mm_per_day"] = monthly["runoff_raw_mm"] / monthly["days"]
        monthly["baseflow_mm_per_day"] = monthly["baseflow_mm"] / monthly["days"]

        monthly["runoff_m3_per_day"] = monthly["runoff_mm_per_day"] * area / 1000.0
        monthly["baseflow_m3_per_day"] = monthly["baseflow_mm_per_day"] * area / 1000.0

        return monthly[["node", "date", "runoff_m3_per_day", "baseflow_m3_per_day"]]


def find_daily_file(root: Path, basin: str, var: str) -> Path:
    """
    Smart filename finder:
    - basin starts with stc/sgr/ptc (case-insensitive)
    - ends with _{var}.daily or contains _{var}.daily
    - prefers the most recently modified match
    """
    root = Path(root)
    basin = basin.lower()
    var = var.lower()

    candidates = []
    # Common patterns observed: "stc01_..._precip.daily"
    # We accept any prefix that starts with basin and any infix, but must include var and end with .daily
    pat = re.compile(rf"^{re.escape(basin)}.*{re.escape(var)}\.daily$", re.IGNORECASE)

    for p in root.rglob("*.daily"):
        name = p.name
        if not name.lower().startswith(basin):
            continue
        if not name.lower().endswith(".daily"):
            continue
        if pat.match(name) or (f"_{var}.daily" in name.lower()):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(f"No .daily file found for basin='{basin}' var='{var}' under {root}")

    # Prefer latest modified
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]



    
def read_infil_and_compare(old_root, new_root, basin, var_, window_start, window_end):
    old_f = find_daily_file(old_root, basin, var_)
    new_f = find_daily_file(new_root, basin, var_)
    
    np = InfilDailyProcessor(new_f)
    np.read()
    np.to_long_timeseries()
    new_monthly = np.monthly().set_index('date').resample('ME').mean()
    
    op = InfilDailyProcessor(old_f)
    op.read()
    op.to_long_timeseries()
    old_monthly = op.monthly().set_index('date').resample('ME').mean() 
    
    
    fig, ax = plt.subplots(1,1, figsize=(11, 7.5))

    ws = pd.to_datetime(window_start)
    we = pd.to_datetime(window_end)
    
    old_color="darkgrey"
    new_color="cornflowerblue"
    
    ax.plot(
        old_monthly.index, 
        old_monthly.value,
        label=old_root.parent.name, 
        color=old_color,
        linewidth = 1.7
    )
    ax.plot(
        new_monthly.index, 
        new_monthly.value,
        label=new_root.parent.name, 
        color=new_color,
        linestyle="--"
    )   
    
    ax.set_title(f"{basin_shortnames[basin]} — {var_} (monthly)")
    ax.set_xlabel("Date")
    ax.set_ylabel(var_ + "(mm/d)")
    ax.grid(True, alpha=0.3)
    
    ax.axvline(
        pd.to_datetime("2019-12-31"),
        linestyle=":",
        linewidth = 1.9,
        color='k'
    )

    ax.set_xlim(
        ws, we 
    )

    fig.suptitle(f"INFIL Monthly Comparison — {basin.upper()} (plot window {ws.date()} to {we.date()})", fontsize=14)
    fig.tight_layout()
    
    return fig,ax 
    

def compare_infil_outputs():
    
    infil_dir = Path('models/infil')
    old_root = infil_dir / "2021 model"
    new_root = infil_dir / "extended model"
    
    outfile = infil_dir / "model output comparison.pdf"
    
    start = "2005-01-01"
    end   = "2025-10-31"
    

    basins = ["ptc", "stc"]#["stc", "ptc", "sgr"]
    vars_ = ["precip", "runoff", "netinf4", "potet"]

    
    with PdfPages(
        outfile
    ) as pdf:
        for v in vars_:
            for b in basins:
            
                fig,ax = read_infil_and_compare(
                    old_root = old_root, 
                    new_root = new_root,
                    basin = b,
                    var_ = v,
                    window_start = start, 
                    window_end = end
                )
                pdf.savefig(fig)
    print(f"Wrote: {outfile}")
    




def write_monthly_recharge_arrays_all_basins(
    infil_root: Path,
    upper_model_ws: Path,
    output_dir: Path,
    basins=("stc", "ptc", "sgr"),
    start_year: int = 1970,
    end_year: int = 2025,
):
    """
    Generates monthly recharge arrays (m/day) from INFIL netinf4
    for ALL specified basins and writes files:

        infil_rech_YYYYMMDD.dat

    One file per month.
    Recharge from all basins is summed together.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load upper model grid
    # --------------------------------------------------
    upper_model = load_model_structure(model_workspace=upper_model_ws)

    grid_builder = SpatialBuilder(
        upper_model,
        crs="epsg:26911"
    )

    grid_gdf = grid_builder._build_grid_gdf()

    if "row" not in grid_gdf.columns:
        grid_gdf["row"] = grid_gdf["i"]
    if "col" not in grid_gdf.columns:
        grid_gdf["col"] = grid_gdf["j"]

    nrow = upper_model.modelgrid.nrow
    ncol = upper_model.modelgrid.ncol

    # --------------------------------------------------
    # 2. Spatial join ONCE per basin → build master mapping
    # --------------------------------------------------
    master_monthly = []

    for basin in basins:

        print(f"Processing recharge for basin: {basin}")

        netinf_file = find_daily_file(infil_root, basin, "netinf4")

        ip = InfilDailyProcessor(netinf_file)
        ip.read()

        monthly = ip.monthly_node_mm_fast()

        if start_year is not None:
            monthly = monthly[monthly["date"].dt.year >= start_year]
        if end_year is not None:
            monthly = monthly[monthly["date"].dt.year <= end_year]

        # convert mm/month → m/day
        monthly["days"] = monthly["date"].dt.days_in_month
        monthly["rch_m_per_day"] = (monthly["value"] / 1000.0) / monthly["days"]

        node_coords = (
            ip.raw[["node", "easting", "northing"]]
            .drop_duplicates()
        )

        node_gdf = gpd.GeoDataFrame(
            node_coords,
            geometry=gpd.points_from_xy(
                node_coords.easting,
                node_coords.northing
            ),
            crs="epsg:26911"
        )

        node_to_grid = gpd.sjoin(
            node_gdf,
            grid_gdf[["row", "col", "geometry"]],
            how="left",
            predicate="within"
        )

        node_to_grid = node_to_grid[["node", "row", "col"]].dropna()

        monthly = monthly.merge(node_to_grid, on="node", how="left")
        monthly = monthly.dropna(subset=["row", "col"])

        monthly["row"] = monthly["row"].astype(int)
        monthly["col"] = monthly["col"].astype(int)

        master_monthly.append(
            monthly[["date", "row", "col", "rch_m_per_day"]]
        )

    # --------------------------------------------------
    # 3. Combine all basins
    # --------------------------------------------------
    combined = pd.concat(master_monthly, ignore_index=True)

    # --------------------------------------------------
    # 4. Vectorized array build per month
    # --------------------------------------------------
    for dt, sub in combined.groupby("date"):

        arr = np.zeros((nrow, ncol))

        rows = sub["row"].values
        cols = sub["col"].values
        vals = sub["rch_m_per_day"].values

        np.add.at(arr, (rows, cols), vals)

        fname = f"infil_rech_{dt.strftime('%Y%m%d')}.dat"
        fpath = output_dir / fname

        np.savetxt(
            fpath,
            arr,
            fmt="%15.8e"
        )

        print(f"Wrote {fpath}")

    print("Recharge writing complete (all basins combined).")


def load_recharge_arrays(directory: Path):

    directory = Path(directory)

    files = sorted(
        directory.glob("infil_rech_*.dat"),
        key=lambda x: x.name
    )

    dates = []
    arrays = []

    for f in files:
        match = re.search(r"infil_rech_(\d{8})\.dat", f.name)
        if not match:
            continue

        dates.append(match.group(1))
        arrays.append(np.loadtxt(f))

    arrays = np.stack(arrays)

    return dates, arrays

def compute_color_limits(arrays, lower=2, upper=98):
    """
    Compute robust global vmin/vmax using percentiles.
    """

    flat = arrays.flatten()
    flat = flat[np.isfinite(flat)]

    vmin = np.percentile(flat, lower)
    vmax = np.percentile(flat, upper)

    return vmin, vmax

def plot_mean_recharge(arrays, vmin=None, vmax=None):

    mean_arr = arrays.mean(axis=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mean_arr, vmin=vmin, vmax=vmax)
    ax.set_title("Mean Recharge (m/day)")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(im, ax=ax)

    return fig

def plot_recharge_for_date(dates, arrays, date_str, vmin=None, vmax=None):
    """
    date_str: 'YYYYMMDD'
    """

    if date_str not in dates:
        raise ValueError(f"{date_str} not found in recharge files")

    idx = dates.index(date_str)
    arr = arrays[idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(arr, vmin=vmin, vmax=vmax)
    ax.set_title(f"Recharge (m/day) — {date_str}")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    fig.colorbar(im, ax=ax)

    return fig

    
    
def animate_recharge(dates, arrays, vmin, vmax, 
                     output_file=Path("models/infil/outputs/recharge_animation.gif")):

    import matplotlib.animation as animation
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(arrays[0], vmin=vmin, vmax=vmax)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    fig.colorbar(im, ax=ax)

    def update(frame):
        im.set_array(arrays[frame])
        ax.set_title(f"Recharge (m/day) — {dates[frame]}")
        return [im]

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(dates),
        interval=200,
        blit=True
    )

    ani.save(output_file, writer="pillow")
    plt.close(fig)

    print(f"Wrote {output_file}")
    
def plot_total_recharge_timeseries(dates, arrays):

    total = arrays.sum(axis=(1,2))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(total)
    ax.set_title("Total Recharge (m³/day equivalent)")
    ax.set_xlabel("Time Index")
    ax.set_ylabel("Sum of Recharge (m/day * cell count)")
    ax.grid(True)

    return fig

def recharge_plotting_summaries(recharge_directory, output_directory):
    recharge_directory = Path(recharge_directory)
    output_directory = Path(output_directory)
    
    
    dates, arrays = load_recharge_arrays(recharge_directory)
    
    # fixed color scale
    vmin, vmax = compute_color_limits(arrays)

    fig1 = plot_mean_recharge(arrays, vmin=vmin, vmax=vmax)
    fig1.savefig(
        output_directory / "mean_recharge.png"
        )

    # plot specific month
    fig_specific = plot_recharge_for_date(
        dates,
        arrays,
        "20190131",
        vmin=vmin,
        vmax=vmax
    )
    fig_specific.savefig(
        output_directory / "recharge_20191231.png"
    )

    fig3 = plot_total_recharge_timeseries(dates, arrays)
    fig3.savefig(output_directory / "total_recharge_timeseries.png")
    
    # animation
    animate_recharge(
        dates,
        arrays,
        vmin=vmin,
        vmax=vmax,
        output_file = output_directory / "infil recharge animation.gif"
    )
    
if __name__ == "__main__":
    write_monthly_recharge_arrays_all_basins(
        infil_root = Path('models/infil/extended model'),
        upper_model_ws = Path('models/calibration/2021 calibrated model/upper'),
        output_dir = Path('models/infil/outputs/recharge arrays')
    )
    recharge_plotting_summaries(
        recharge_directory = Path('models/infil/outputs/recharge/arrays'), 
        output_directory = Path('models/infil/outputs/recharge')
    )
    compare_infil_outputs()
