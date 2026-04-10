from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import geopandas as gpd
from shapely.ops import unary_union
import contextily as cx 


from src.get import PumpingBuilder
from src.spatial_utils import SpatialBuilder


# ======================================================
# CONFIG
# ======================================================

CRS = "epsg:26911"


# ======================================================
# HELPERS
# ======================================================

def normalize_flux_df(df, flux_col, source):
    """
    Normalize WEL and MNW dataframes to a common schema.
    """
    out = df.copy().reset_index()

    out["flux"] = out[flux_col]
    out["source"] = source

    return out[
        ["date", "stress_period", "layer", "row", "column", "flux", "source"]
    ]


def remove_contextily_attribution(ax):
    for artist in ax.texts:
        if "©" in artist.get_text() or "OpenStreetMap" in artist.get_text():
            artist.remove()

# ======================================================
# MAIN PROCESSOR
# ======================================================

class LowerPumpingProcessor:
    def __init__(self, model_workspace: Path, crs: str = CRS):
        self.model_workspace = Path(model_workspace)
        self.crs = crs

        # -------------------------
        # Load pumping data
        # -------------------------
        self.pb = PumpingBuilder(self.model_workspace, crs)

        self.wel_df = normalize_flux_df(
            self.pb.well_data._df,
            flux_col="flux",
            source="WEL"
        )

        self.mnw_df = normalize_flux_df(
            self.pb.mnw_data._df,
            flux_col="qdes",
            source="MNW"
        )

        self.flux_df = pd.concat(
            [self.wel_df, self.mnw_df],
            ignore_index=True
        )

        # -------------------------
        # Spatial grid
        # -------------------------
        self.model = self.pb.model
        self.spatial = SpatialBuilder(self.model, crs)
        self.grid = self.spatial.grid_gdf.copy()

        self._attach_centroids()
        self.domain_outline = self._build_active_domain_outline()


    # --------------------------------------------------
    # Spatial helpers
    # --------------------------------------------------

    def _attach_centroids(self):
        self.grid["x"] = self.grid.geometry.centroid.x
        self.grid["y"] = self.grid.geometry.centroid.y

    def _build_active_domain_outline(self):
        """
        Build a single polygon outlining the active model domain.
        """
        active = self.model.bas6.ibound.array.sum(axis=0)
        geogrid = self.grid
        geogrid['active'] = active.flatten()
        geogrid = geogrid.loc[geogrid['active']>0]
        geom = unary_union(geogrid.geometry.values)

        # Handle MultiPolygon safely
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)

        return geom.exterior


    # --------------------------------------------------
    # PRODUCT 1: BUDGET SUMMARIES
    # --------------------------------------------------

    def build_monthly_budget(self) -> pd.DataFrame:
        """
        Monthly flux totals by package (WEL / MNW).
        """
        budget = (
            self.flux_df
            .groupby(["date", "source"])["flux"]
            .sum()
            .unstack("source")
            .fillna(0)
            .sort_index()
        )

        return budget

    def plot_budget_timeseries(self):
        budget = self.build_monthly_budget()

        fig, ax = plt.subplots(figsize=(12, 4))
        budget.plot(ax=ax)
        ax.set_ylabel("Flux (model units)")
        ax.set_title("Lower Model Pumping / Recharge Budget")
        ax.grid(True)

        fig.savefig(OUTPUT_DIR / "monthly_budget_timeseries.png", dpi=200)
        plt.close(fig)

    # --------------------------------------------------
    # PRODUCT 2: SPATIAL FLUX MAPS
    # --------------------------------------------------

    def build_spatial_flux(self, year: int, source: str) -> gpd.GeoDataFrame:
        """
        Aggregate annual flux by cell and join to grid.
        """
        df = self.flux_df.copy()
        df["year"] = df["date"].dt.year

        agg = (
            df.query("year == @year and source == @source")
            .groupby(["row", "column"])["flux"]
            .sum()
            .reset_index()
        )

        gdf = self.grid.merge(
            agg,
            left_on=["row", "col"],
            right_on=["row", "column"],
            how="left"
        )

        # gdf["flux"] = gdf["flux"].fillna(0)
        gdf['flux'] = gdf['flux'].dropna()
        return gdf

    def plot_spatial_flux(self, year: int, source: str):
        gdf = self.build_spatial_flux(year, source)

        fig, ax = plt.subplots(figsize=(6, 6))
        gdf.plot(
            column="flux",
            cmap="coolwarm",
            legend=True,
            ax=ax
        )

        try:
            cx.add_basemap(ax, 
                        crs=CRS,
                        source=cx.providers.Esri.WorldTopoMap)
            remove_contextily_attribution(ax)
        except: 
            print('internet security probably turned on - CONTEXILY FAIL')
        
        ax.set_title(f"{source} Flux – {year}")
        ax.set_axis_off()

        fname = OUTPUT_DIR / f"{source.lower()}_flux_map_{year}.png"
        fig.savefig(fname, dpi=200)
        plt.close(fig)

    # --------------------------------------------------
    # PRODUCT 3: ANIMATED BUBBLE PLOT
    # --------------------------------------------------

    def animate_flux_bubbles(self, source: str = None):
        """
        Animated bubble plot through time.
        If source is None, includes both WEL and MNW.
        """
        df = self.flux_df.copy()

        if source:
            df = df[df["source"] == source]

        df = df.merge(
            self.grid[["row", "col", "x", "y"]],
            left_on=["row", "column"],
            right_on=["row", "col"],
            how="left"
        )

        df = df.dropna(subset=["x", "y"])

        # Scale bubble sizes
        df["size"] = df["flux"].abs()
        scale = df["size"].quantile(0.95)
        if scale > 0:
            df["size"] = (df["size"] / scale).clip(0, 3)

        dates = sorted(df["date"].dropna().unique())

        fig, ax = plt.subplots(figsize=(6, 6))

        def update(date):
            ax.clear()

            # ---- plot active domain outline
            x, y = self.domain_outline.xy
            ax.plot(x, y, color="black", linewidth=1.0, zorder=1)

            # ---- bubbles
            d = df[df["date"] == date]

            ax.scatter(
                d["x"],
                d["y"],
                s=200 * d["size"],
                c=d["flux"],
                cmap="coolwarm",
                alpha=0.7,
                edgecolor="k",
                zorder=2
            )

            ax.set_title(
                f"{source or 'WEL + MNW'} Fluxes – {date.strftime('%Y-%m')}"
            )
            ax.set_aspect("equal")
            ax.set_axis_off()
            
            try:
                cx.add_basemap(ax, 
                            crs=CRS,
                            source=cx.providers.Esri.WorldTopoMap)
                remove_contextily_attribution(ax)
            except: 
                print('internet security probably turned on - CONTEXILY FAIL')


        ani = animation.FuncAnimation(
            fig,
            update,
            frames=dates,
            interval=250
        )

        out = OUTPUT_DIR / f"flux_bubbles_{source or 'combined'}.gif"
        ani.save(out, dpi=150)
        plt.close(fig)

        return out


# ======================================================
# SCRIPT ENTRY POINT
# ======================================================

if __name__ == "__main__":

    model_ws = Path('models/calibration/2021 calibrated model/lower')
    OUTPUT_DIR = model_ws / "outputs" / "lower_processing"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    proc = LowerPumpingProcessor(model_ws)

    # ---- Budgets
    proc.plot_budget_timeseries()

    # ---- Spatial maps (example years)
    for yr in [2017]:
        proc.plot_spatial_flux(yr, source="MNW")
        proc.plot_spatial_flux(yr, source="WEL")

    # ---- Animations
    proc.animate_flux_bubbles(source="MNW")
    proc.animate_flux_bubbles(source="WEL")
    proc.animate_flux_bubbles(source=None)
