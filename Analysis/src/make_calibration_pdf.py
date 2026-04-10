"""
make_calibration_pdf.py - Calibration summary PDF generator
============================================================
Generates a multi-page PDF comparing simulated vs observed heads.

Usage:
    from make_calibration_pdf import make_calibration_pdf
    stats = make_calibration_pdf(sim_csv, obs_csv, lookup_csv, output_pdf)

Or from command line:
    python src/make_calibration_pdf.py

Each well page shows:
  - Left:   Time series (sim navy line, obs hollow red circles)
  - Center: Violin plots of sim vs obs for overlap period
  - Right:  Well location on model grid

Upfront summary pages show:
  - RMSE map across the model (with basemap)
  - ME map across the model (with basemap)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import geopandas as gpd
import flopy

try:
    import contextily as cx
    HAS_CONTEXTILY = True
except ImportError:
    HAS_CONTEXTILY = False


# =============================================================================
# Head extraction from binary .hds files
# =============================================================================

def extract_sim_heads(
    hds_path: Path,
    lookup_csv: Path,
    model_start: str = "1970-01-01",
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """
    Extract simulated heads from a MODFLOW .hds binary file
    at observation well locations.

    Parameters
    ----------
    hds_path : path to .hds binary head file
    lookup_csv : path to CSV with columns: targetname, row, col
    model_start : model start date for stress period -> date mapping
    output_csv : if provided, write results to this CSV

    Returns
    -------
    DataFrame indexed by datetime, columns = "{wellname}_Lay{n}" for each layer
    """
    hds_path, lookup_csv = Path(hds_path), Path(lookup_csv)
    lookup = pd.read_csv(lookup_csv)

    hf = flopy.utils.HeadFile(str(hds_path))
    kstpkper = hf.get_kstpkper()
    nlay = hf.get_data(kstpkper=kstpkper[0]).shape[0]

    # Build date index from stress periods
    ms = pd.Timestamp(model_start)
    dates = [ms + pd.DateOffset(months=int(sp)) for _, sp in kstpkper]

    # Get unique well locations
    wells = lookup[["targetname", "row", "col"]].drop_duplicates(subset="targetname")

    # Extract heads at all well locations for all time steps
    # Pre-read all time steps (faster than per-well random access)
    all_heads = {}
    for kstp, kper in kstpkper:
        all_heads[(kstp, kper)] = hf.get_data(kstpkper=(kstp, kper))
    hf.close()

    result = {"datetime": dates}
    skipped = 0
    for _, well in wells.iterrows():
        r, c = int(well["row"]), int(well["col"])
        name = well["targetname"]

        # Check if well is in active domain (first time step, layer 0)
        test_val = float(all_heads[kstpkper[0]][0, r, c])
        if test_val <= -9000:
            skipped += 1
            continue

        for lay in range(nlay):
            col_name = f"{name}_Lay{lay + 1}"
            heads = [float(all_heads[kk][lay, r, c]) for kk in kstpkper]
            result[col_name] = heads

    print(f"  Active wells: {len(wells) - skipped}, skipped (inactive): {skipped}")

    df = pd.DataFrame(result).set_index("datetime")

    # Convert meters to feet (MODFLOW model uses meters internally,
    # observations are in feet amsl)
    M_TO_FT = 1.0 / 0.3048
    data_cols = [c for c in df.columns]
    for c in data_cols:
        mask = df[c] > -9000
        df.loc[mask, c] = df.loc[mask, c] * M_TO_FT

    if output_csv is not None:
        output_csv = Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv)
        print(f"Wrote sim_head.csv: {output_csv} ({len(df)} periods, {len(df.columns)} columns)")

    return df


def _compute_well_stats(sim, obs_raw, lookup):
    """Compute calibration statistics for all wells in sim_head CSV."""
    sim_well_names = sorted(set(c.rsplit("_", 1)[0] for c in sim.columns))
    results = []

    for well_name in sim_well_names:
        sim_cols = [c for c in sim.columns if c.startswith(well_name + "_Lay")]
        if not sim_cols:
            continue

        obs_well = obs_raw.loc[obs_raw.targetname == well_name].copy()
        obs_well = obs_well.set_index("datetime").sort_index()

        well_lookup = lookup.loc[lookup.targetname == well_name]
        if len(well_lookup) == 0:
            continue
        row_idx = int(well_lookup.iloc[0]["row"])
        col_idx = int(well_lookup.iloc[0]["col"])

        # Find best layer with valid simulated data
        best_layer = None
        for col in sim_cols:
            vals = sim[col].values
            if np.sum(vals > -9000) > 100:
                best_layer = col
                break
        if best_layer is None:
            best_layer = sim_cols[0]

        layer_num = int(best_layer.split("_Lay")[1])
        sim_series = sim[best_layer].copy()
        sim_series = sim_series.loc[sim_series > -30000]

        if len(sim_series) < 10:
            continue

        # Nearest-month matching for stats
        merged = pd.DataFrame()
        me = mae = rmse = np.nan
        n_pairs = 0

        if len(obs_well) > 0:
            merged = pd.merge_asof(
                obs_well["head_ft"].reset_index().rename(columns={"datetime": "date"}),
                sim_series.reset_index().rename(columns={best_layer: "sim", "datetime": "date"}),
                on="date", direction="nearest", tolerance=pd.Timedelta("45D"),
            ).dropna()
            n_pairs = len(merged)
            if n_pairs >= 3:
                residuals = merged["head_ft"] - merged["sim"]
                me = residuals.mean()
                mae = residuals.abs().mean()
                rmse = np.sqrt((residuals ** 2).mean())

        results.append({
            "well": well_name,
            "layer": layer_num,
            "row": row_idx,
            "col": col_idx,
            "n_obs": len(obs_well),
            "n_pairs": n_pairs,
            "ME_ft": me,
            "MAE_ft": mae,
            "RMSE_ft": rmse,
            "best_layer_col": best_layer,
            "sim_series": sim_series,
            "obs_well": obs_well,
            "merged": merged,
        })

    return results


def _make_summary_maps(pdf, stats_df, lookup, wells_shp_path=None):
    """Generate RMSE and ME spatial maps as the first pages of the PDF."""
    valid = stats_df.dropna(subset=["RMSE_ft"]).copy()
    if len(valid) == 0:
        return

    # Build GeoDataFrame from stats + lookup coordinates
    well_locs = lookup[["targetname", "row", "col"]].drop_duplicates(subset="targetname")
    valid = valid.merge(well_locs, left_on="well", right_on="targetname", how="left",
                        suffixes=("", "_lkp"))

    # Try to get real coordinates from shapefile
    use_basemap = False
    if wells_shp_path and Path(wells_shp_path).exists():
        shp = gpd.read_file(wells_shp_path).to_crs("epsg:3857")
        shp = shp.rename(columns={"targetname": "well_shp"})
        valid = valid.merge(
            shp[["well_shp", "geometry"]],
            left_on="well", right_on="well_shp", how="left",
        )
        valid = gpd.GeoDataFrame(valid, geometry="geometry", crs="epsg:3857")
        valid = valid.dropna(subset=["geometry"])
        if len(valid) > 0 and HAS_CONTEXTILY:
            use_basemap = True

    for metric, cmap, label, norm_type in [
        ("RMSE_ft", "YlOrRd", "RMSE (ft)", "linear"),
        ("ME_ft", "RdBu_r", "ME (ft)", "diverging"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 8))

        if use_basemap:
            vals = valid[metric].values
            if norm_type == "diverging":
                vmax = max(abs(np.nanmin(vals)), abs(np.nanmax(vals)))
                norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
            else:
                norm = None

            sc = valid.plot(
                ax=ax, column=metric, cmap=cmap, norm=norm,
                legend=True, markersize=80, edgecolor="black", linewidth=0.5,
                legend_kwds={"label": label, "shrink": 0.6},
            )
            try:
                cx.add_basemap(ax, source=cx.providers.Esri.WorldTopoMap, zoom=12)
            except Exception:
                pass
            ax.set_title(f"Calibration {label} by Well", fontsize=14, fontweight="bold")
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
        else:
            # Fallback: plot on row/col grid
            vals = valid[metric].values
            if norm_type == "diverging":
                vmax = max(abs(np.nanmin(vals)), abs(np.nanmax(vals)))
                norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
            else:
                norm = None
            sc = ax.scatter(
                valid["col"], valid["row"], c=vals, cmap=cmap, norm=norm,
                s=80, edgecolor="black", linewidth=0.5, zorder=5,
            )
            plt.colorbar(sc, ax=ax, label=label, shrink=0.6)
            ax.set_xlim(0, 305)
            ax.set_ylim(193, 0)
            ax.set_aspect("equal")
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            ax.set_title(f"Calibration {label} by Well", fontsize=14, fontweight="bold")

        # Annotate well names
        for _, r in valid.iterrows():
            if use_basemap and hasattr(r, "geometry") and r.geometry is not None:
                x, y = r.geometry.x, r.geometry.y
            else:
                x, y = r["col"], r["row"]
            ax.annotate(
                r["well"].split("E")[-1][:6],
                (x, y), fontsize=5, alpha=0.7,
                xytext=(3, 3), textcoords="offset points",
            )

        # Summary stats text
        mean_val = valid[metric].mean()
        med_val = valid[metric].median()
        fig.text(
            0.02, 0.02,
            f"Mean {label}: {mean_val:.1f}  |  Median: {med_val:.1f}  |  n={len(valid)} wells",
            fontsize=10, fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
        )

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)
        print(f"  Summary map: {label}")


def make_calibration_pdf(
    sim_csv: Path = Path("models/calibration/2021 calibrated model/lower/sim_head.csv"),
    obs_csv: Path = Path("observations/head/usgs_observed_head_raw.csv"),
    lookup_csv: Path = Path("observations/head/head_lookup_rowcol.csv"),
    wells_shp: Path = Path("observations/head/shp/usgs_monitoring_wells.shp"),
    ibound_path: Path = Path("models/calibration/2021 calibrated model/lower/Model_arrays/IboundLay1.txt"),
    output_pdf: Path = Path("observations/head/calibration_summary.pdf"),
    hds_path: Path | None = None,
    model_start: str = "1970-01-01",
) -> pd.DataFrame:
    """
    Generate calibration summary PDF.

    Parameters
    ----------
    sim_csv : path to simulated heads CSV. If hds_path is provided,
              this is used as the output path for extracted heads.
    obs_csv : path to observed heads CSV (columns: datetime, head_ft, targetname, head_m)
    lookup_csv : path to well lookup CSV (columns: targetname, row, col)
    wells_shp : path to monitoring wells shapefile (for basemap)
    ibound_path : path to IboundLay1.txt for grid outline
    output_pdf : output PDF path
    hds_path : if provided, extract sim heads from .hds binary file
               (regenerates sim_csv from scratch)
    model_start : model start date for .hds extraction

    Returns
    -------
    DataFrame with per-well calibration statistics
    """
    sim_csv, obs_csv, lookup_csv = Path(sim_csv), Path(obs_csv), Path(lookup_csv)
    output_pdf = Path(output_pdf)
    ibound_path = Path(ibound_path)

    # Extract from .hds if requested (regenerates sim_csv)
    if hds_path is not None:
        print(f"Extracting simulated heads from {hds_path}...")
        sim = extract_sim_heads(
            hds_path=hds_path,
            lookup_csv=lookup_csv,
            model_start=model_start,
            output_csv=sim_csv,
        )
    else:
        sim = pd.read_csv(sim_csv, index_col=0, parse_dates=True)
    obs_raw = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs_raw = obs_raw.loc[obs_raw.head_ft > -9000]
    lookup = pd.read_csv(lookup_csv)
    ibound = np.loadtxt(ibound_path) if ibound_path.exists() else None

    print(f"Computing stats for {len(set(c.rsplit('_',1)[0] for c in sim.columns))} wells...")
    well_results = _compute_well_stats(sim, obs_raw, lookup)

    # Build stats DataFrame (without heavy objects)
    stats_df = pd.DataFrame([
        {k: v for k, v in r.items() if k not in ("sim_series", "obs_well", "merged", "best_layer_col")}
        for r in well_results
    ])

    print(f"Generating PDF ({len(well_results)} well pages + 2 summary maps)...")

    with PdfPages(str(output_pdf)) as pdf:

        # ---- Summary maps (first 2 pages) ----
        _make_summary_maps(pdf, stats_df, lookup, wells_shp)

        # ---- Per-well pages ----
        for wr in well_results:
            well_name = wr["well"]
            layer_num = wr["layer"]
            row_idx, col_idx = wr["row"], wr["col"]
            sim_series = wr["sim_series"]
            obs_well = wr["obs_well"]
            merged = wr["merged"]
            me, mae, rmse, n_pairs = wr["ME_ft"], wr["MAE_ft"], wr["RMSE_ft"], wr["n_pairs"]

            fig = plt.figure(figsize=(16, 5))
            gs = GridSpec(1, 3, width_ratios=[5, 1.2, 1.5], wspace=0.3)

            # -- Panel 1: Time series --
            ax1 = fig.add_subplot(gs[0])
            ax1.plot(sim_series.index, sim_series.values, "-", color="navy", linewidth=1, label="Simulated", zorder=2)
            if len(obs_well) > 0:
                ax1.scatter(
                    obs_well.index, obs_well["head_ft"],
                    facecolors="none", edgecolors="red", s=20, linewidths=0.8, label="Observed", zorder=3,
                )
            ax1.set_xlabel("Date")
            ax1.set_ylabel("Head (ft amsl)")
            ax1.set_title(f"{well_name}  (Row {row_idx}, Col {col_idx}, Layer {layer_num})", fontsize=11, fontweight="bold")
            ax1.legend(fontsize=8, loc="best")
            ax1.grid(True, alpha=0.2)

            # -- Panel 2: Violin plots --
            ax2 = fig.add_subplot(gs[1])
            if n_pairs >= 5 and len(merged) >= 5:
                sim_vals = merged["sim"].values
                obs_vals = merged["head_ft"].values

                parts_sim = ax2.violinplot([sim_vals], positions=[0], showmedians=True, widths=0.6)
                for pc in parts_sim["bodies"]:
                    pc.set_facecolor("navy"); pc.set_alpha(0.3)
                for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                    parts_sim[key].set_color("navy")

                parts_obs = ax2.violinplot([obs_vals], positions=[1], showmedians=True, widths=0.6)
                for pc in parts_obs["bodies"]:
                    pc.set_facecolor("red"); pc.set_alpha(0.3)
                for key in ("cmedians", "cmins", "cmaxes", "cbars"):
                    parts_obs[key].set_color("red")

                ax2.set_xticks([0, 1])
                ax2.set_xticklabels(["Sim", "Obs"], fontsize=8)
            else:
                ax2.text(0.5, 0.5, "Insufficient\noverlap", ha="center", va="center", fontsize=8, transform=ax2.transAxes)
                ax2.set_xticks([])

            ax2.set_ylabel("")
            ax2.set_title("Distribution", fontsize=9)
            ax2.yaxis.set_visible(False)
            ax2.set_ylim(ax1.get_ylim())

            # -- Panel 3: Location map --
            ax3 = fig.add_subplot(gs[2])
            if ibound is not None:
                active_r, active_c = np.where(ibound > 0)
                ax3.scatter(active_c, active_r, c="lightblue", s=0.05, alpha=0.3, rasterized=True)
            for _, wrow in lookup.iterrows():
                ax3.plot(wrow["col"], wrow["row"], ".", color="gray", markersize=1)
            ax3.plot(col_idx, row_idx, "s", color="red", markersize=8, markeredgecolor="black", markeredgewidth=0.5, zorder=5)
            ax3.set_xlim(0, 305)
            ax3.set_ylim(193, 0)
            ax3.set_aspect("equal")
            ax3.set_title("Location", fontsize=9)
            ax3.set_xlabel("Column", fontsize=7)
            ax3.set_ylabel("Row", fontsize=7)
            ax3.tick_params(labelsize=6)

            # Stats annotation
            if not np.isnan(me):
                stats_text = f"ME:   {me:+.1f} ft\nMAE:  {mae:.1f} ft\nRMSE: {rmse:.1f} ft\nn:    {n_pairs}"
            else:
                stats_text = "No overlap data"
            fig.text(
                0.98, 0.02, stats_text, fontsize=8, ha="right", va="bottom",
                fontfamily="monospace", bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
            )

            fig.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

            if not np.isnan(me):
                print(f"  {well_name} (Lay{layer_num}): ME={me:+.1f}, RMSE={rmse:.1f}, n={n_pairs}")
            else:
                print(f"  {well_name}: no overlap")

    # Write stats CSV
    stats_path = output_pdf.with_suffix(".csv")
    stats_df.to_csv(stats_path, index=False, float_format="%.2f")
    print(f"\nPDF saved: {output_pdf}")
    print(f"Stats CSV: {stats_path}")
    valid_stats = stats_df.dropna(subset=["RMSE_ft"])
    print(f"Overall mean RMSE: {valid_stats.RMSE_ft.mean():.1f} ft ({len(valid_stats)} wells)")
    return stats_df


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    make_calibration_pdf()
