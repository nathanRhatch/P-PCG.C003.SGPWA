"""
make_calibration_comparison_pdf.py - Compare original vs extended model calibration
===================================================================================
Generates a PDF showing both models on the same plots for direct comparison.

Pages:
  1. Summary stats comparison table
  2. RMSE comparison map (original vs extended, side by side)
  3. ME comparison map
  4. RMSE change map (extended - original)
  5. Scatter: Original vs Extended (RMSE and ME)
  6-8. Water budget comparison (lower model, upper model, net summary)
  9+. Per-well hydrographs with both sim lines + observed + location inset
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from pathlib import Path
import geopandas as gpd
import flopy

try:
    import contextily as cx
    HAS_CX = True
except ImportError:
    HAS_CX = False


# =============================================================================
# Water budget helpers
# =============================================================================

def _read_listing_budget(lst_path, model_start="1970-01-01"):
    """
    Read volumetric budget from a MODFLOW listing file using flopy.

    Returns DataFrame indexed by date with columns for each budget component
    (m3/d rates, converted from volumetric totals).
    """
    lst_path = Path(lst_path)
    if not lst_path.exists():
        print(f"  WARNING: listing file not found: {lst_path}")
        return pd.DataFrame()

    lst = flopy.utils.MfListBudget(str(lst_path))
    inc, cum = lst.get_budget()

    if len(inc) == 0:
        return pd.DataFrame()

    # Keep only the last time step per stress period (steady-state rate)
    df = pd.DataFrame(inc)
    df["stress_period"] = df["stress_period"].astype(int)
    last_ts = df.groupby("stress_period")["totim"].idxmax()
    df = df.loc[last_ts].reset_index(drop=True)

    # Build date index
    ms = pd.Timestamp(model_start)
    df["date"] = [ms + pd.DateOffset(months=int(sp)) for sp in df["stress_period"]]
    df = df.set_index("date")

    # Convert volumes to rates (m3/d) by dividing by time step length
    vol_cols = [c for c in df.columns if c not in
                ("totim", "time_step", "stress_period", "tslen",
                 "TOTAL_IN", "TOTAL_OUT", "IN-OUT", "PERCENT_DISCREPANCY")]
    for c in vol_cols:
        df[c] = df[c] / df["tslen"]

    # Also convert totals
    for c in ("TOTAL_IN", "TOTAL_OUT"):
        if c in df.columns:
            df[c] = df[c] / df["tslen"]

    return df


def _budget_to_annual_af(budget_df, components_in, components_out):
    """
    Convert budget DataFrame to annual AF for specified IN and OUT components.

    Returns dict of {component_name: annual_af_series}.
    """
    AF_TO_M3 = 1233.48184
    results = {}
    budget_df = budget_df.copy()
    budget_df["year"] = budget_df.index.year
    budget_df["days"] = budget_df.index.days_in_month

    for name, col in components_in.items():
        if col in budget_df.columns:
            annual = (budget_df[col] * budget_df["days"]).groupby(budget_df["year"]).sum() / AF_TO_M3
            results[name] = annual

    for name, col in components_out.items():
        if col in budget_df.columns:
            annual = (budget_df[col] * budget_df["days"]).groupby(budget_df["year"]).sum() / AF_TO_M3
            results[name] = -annual  # negative for outflows

    return results


def _plot_budget_comparison(ax, cal_components, ext_components, title,
                            bar_width=0.35):
    """Plot stacked bar chart comparing budget components between two models."""
    # Collect all component names
    all_names = list(dict.fromkeys(list(cal_components.keys()) + list(ext_components.keys())))

    # Build annual DataFrames
    cal_df = pd.DataFrame({n: cal_components.get(n, pd.Series(dtype=float)) for n in all_names})
    ext_df = pd.DataFrame({n: ext_components.get(n, pd.Series(dtype=float)) for n in all_names})

    # Average over common years
    common_years = sorted(set(cal_df.index) & set(ext_df.index))
    if len(common_years) < 2:
        ax.text(0.5, 0.5, "Insufficient overlap", ha="center", va="center",
                transform=ax.transAxes)
        return

    cal_avg = cal_df.loc[common_years].mean()
    ext_avg = ext_df.loc[common_years].mean()

    # Separate inflows (positive) and outflows (negative)
    x = np.arange(len(all_names))
    ax.barh(x - bar_width / 2, cal_avg.values, bar_width, label="Calibrated",
            color="steelblue", edgecolor="black", linewidth=0.5)
    ax.barh(x + bar_width / 2, ext_avg.values, bar_width, label="Extended",
            color="salmon", edgecolor="black", linewidth=0.5)

    ax.set_yticks(x)
    ax.set_yticklabels(all_names, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_xlabel(f"Average Annual Flux (AF/yr), {common_years[0]}-{common_years[-1]}")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2, axis="x")

    # Annotate values
    for i, name in enumerate(all_names):
        cv, ev = cal_avg[name], ext_avg[name]
        for val, yoff in [(cv, -bar_width / 2), (ev, bar_width / 2)]:
            if not np.isnan(val) and abs(val) > 10:
                ax.text(val, i + yoff, f" {val:,.0f}", va="center",
                        ha="left" if val >= 0 else "right", fontsize=7)


def _plot_budget_timeseries(ax, cal_budget, ext_budget, components, title,
                            ylabel="Rate (AF/yr)"):
    """Plot time series of budget components for both models."""
    AF_TO_M3 = 1233.48184
    colors = plt.cm.tab10(np.linspace(0, 1, len(components)))

    for i, (name, col) in enumerate(components.items()):
        # Calibrated
        if len(cal_budget) > 0 and col in cal_budget.columns:
            cal_annual = (cal_budget[col] * cal_budget.index.days_in_month).groupby(
                cal_budget.index.year).sum() / AF_TO_M3
            ax.plot(cal_annual.index, cal_annual.values, "-", color=colors[i],
                    linewidth=1.2, label=f"{name} (cal)")

        # Extended
        if len(ext_budget) > 0 and col in ext_budget.columns:
            ext_annual = (ext_budget[col] * ext_budget.index.days_in_month).groupby(
                ext_budget.index.year).sum() / AF_TO_M3
            ax.plot(ext_annual.index, ext_annual.values, "--", color=colors[i],
                    linewidth=1.2, label=f"{name} (ext)")

    ax.axvline(2019.5, color="black", ls=":", alpha=0.5)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.grid(True, alpha=0.2)


# =============================================================================
# Main comparison PDF
# =============================================================================

def make_comparison_pdf(
    orig_sim_csv=Path("models/calibration/2021 calibrated model/lower/sim_head_original.csv"),
    ext_sim_csv=Path("models/calibration/2021 extended model/lower/sim_head_extended.csv"),
    orig_stats_csv=Path("observations/head/calibration_original.csv"),
    ext_stats_csv=Path("observations/head/calibration_extended.csv"),
    obs_csv=Path("observations/head/usgs_observed_head_raw.csv"),
    lookup_csv=Path("observations/head/head_lookup_rowcol.csv"),
    wells_shp=Path("observations/head/shp/usgs_monitoring_wells.shp"),
    ibound_path=Path("models/calibration/2021 extended model/lower/Model_arrays/IboundLay1.txt"),
    cal_lower_lst=Path("models/calibration/2021 calibrated model/lower/Lower.lst"),
    ext_lower_lst=Path("models/calibration/2021 extended model/lower/Lower.lst"),
    cal_upper_lst=Path("models/calibration/2021 calibrated model/upper/UpperList.lst"),
    ext_upper_lst=Path("models/calibration/2021 extended model/upper/UpperList.lst"),
    output_pdf=Path("observations/head/calibration_comparison.pdf"),
):
    AF_TO_M3 = 1233.48184

    # Load data
    orig_sim = pd.read_csv(orig_sim_csv, index_col=0, parse_dates=True)
    ext_sim = pd.read_csv(ext_sim_csv, index_col=0, parse_dates=True)
    orig_stats = pd.read_csv(orig_stats_csv)
    ext_stats = pd.read_csv(ext_stats_csv)
    obs_raw = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs_raw = obs_raw.loc[obs_raw.head_ft > -9000]
    lookup = pd.read_csv(lookup_csv)
    ibound = np.loadtxt(ibound_path) if Path(ibound_path).exists() else np.ones((193, 305))

    # Merge stats
    merged_stats = orig_stats.merge(ext_stats, on="well", suffixes=("_orig", "_ext"))
    merged_stats["RMSE_diff"] = merged_stats["RMSE_ft_ext"] - merged_stats["RMSE_ft_orig"]
    merged_stats["ME_diff"] = merged_stats["ME_ft_ext"] - merged_stats["ME_ft_orig"]

    # Well locations for maps
    well_locs = lookup[["targetname", "row", "col"]].drop_duplicates(subset="targetname")
    merged_stats = merged_stats.merge(well_locs, left_on="well", right_on="targetname", how="left")

    # Try shapefile for basemap
    use_shp = False
    shp_map = {}
    if Path(wells_shp).exists():
        shp = gpd.read_file(wells_shp).to_crs("epsg:3857")
        shp_map = dict(zip(shp.targetname, shp.geometry))
        merged_stats["geometry"] = merged_stats["well"].map(shp_map)
        geo_valid = merged_stats.dropna(subset=["geometry", "RMSE_ft_orig"])
        if len(geo_valid) > 0:
            geo_valid = gpd.GeoDataFrame(geo_valid, geometry="geometry", crs="epsg:3857")
            use_shp = True

    # Wells to plot (common, with valid stats in both)
    valid = merged_stats.dropna(subset=["RMSE_ft_orig", "RMSE_ft_ext"])

    # Common well names for hydrographs
    orig_wells = set(c.rsplit("_Lay", 1)[0] for c in orig_sim.columns)
    ext_wells = set(c.rsplit("_Lay", 1)[0] for c in ext_sim.columns)
    common_wells = sorted(orig_wells & ext_wells)

    print(f"Wells in both models: {len(common_wells)}")
    print(f"Wells with stats in both: {len(valid)}")

    # ---- Read listing file budgets ----
    print("  Reading listing file budgets...")
    cal_lower_bud = _read_listing_budget(cal_lower_lst)
    ext_lower_bud = _read_listing_budget(ext_lower_lst)
    cal_upper_bud = _read_listing_budget(cal_upper_lst)
    ext_upper_bud = _read_listing_budget(ext_upper_lst)

    with PdfPages(str(output_pdf)) as pdf:

        # ============================================================
        # PAGE 1: Summary stats comparison
        # ============================================================
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis("off")
        ax.set_title("Calibration Comparison: Original vs Extended Model", fontsize=16, fontweight="bold", pad=20)

        v = valid
        summary = (
            f"{'Metric':<30s} {'Original (1970-2019)':<25s} {'Extended (1970-2025)':<25s}\n"
            f"{'='*80}\n"
            f"{'Wells with stats':<30s} {len(orig_stats.dropna(subset=['RMSE_ft'])):<25d} {len(ext_stats.dropna(subset=['RMSE_ft'])):<25d}\n"
            f"{'Mean RMSE (ft)':<30s} {v.RMSE_ft_orig.mean():<25.1f} {v.RMSE_ft_ext.mean():<25.1f}\n"
            f"{'Median RMSE (ft)':<30s} {v.RMSE_ft_orig.median():<25.1f} {v.RMSE_ft_ext.median():<25.1f}\n"
            f"{'Mean ME (ft)':<30s} {v.ME_ft_orig.mean():<25.1f} {v.ME_ft_ext.mean():<25.1f}\n"
            f"{'Median ME (ft)':<30s} {v.ME_ft_orig.median():<25.1f} {v.ME_ft_ext.median():<25.1f}\n"
            f"{'Mean MAE (ft)':<30s} {v.MAE_ft_orig.mean():<25.1f} {v.MAE_ft_ext.mean():<25.1f}\n"
            f"\n{'Wells improved (RMSE down >10 ft)':<30s} {(v.RMSE_diff < -10).sum():<25d}\n"
            f"{'Wells degraded (RMSE up >10 ft)':<30s} {(v.RMSE_diff > 10).sum():<25d}\n"
            f"{'Wells similar (|diff| < 10 ft)':<30s} {(v.RMSE_diff.abs() <= 10).sum():<25d}\n"
        )
        ax.text(0.05, 0.90, summary, transform=ax.transAxes, fontsize=11,
                fontfamily="monospace", verticalalignment="top")

        # Top 10 worst degradation
        worst = v.nlargest(10, "RMSE_diff")
        worst_text = "\nTop 10 Wells with Largest RMSE Increase:\n" + "-" * 60 + "\n"
        worst_text += f"{'Well':<25s} {'Orig':>8s} {'Ext':>8s} {'Diff':>8s}\n"
        for _, r in worst.iterrows():
            worst_text += f"{r.well:<25s} {r.RMSE_ft_orig:>8.1f} {r.RMSE_ft_ext:>8.1f} {r.RMSE_diff:>+8.1f}\n"
        ax.text(0.05, 0.35, worst_text, transform=ax.transAxes, fontsize=9,
                fontfamily="monospace", verticalalignment="top")

        # Top 10 most improved
        best = v.nsmallest(10, "RMSE_diff")
        best_text = "\nTop 10 Wells with Largest RMSE Decrease:\n" + "-" * 60 + "\n"
        best_text += f"{'Well':<25s} {'Orig':>8s} {'Ext':>8s} {'Diff':>8s}\n"
        for _, r in best.iterrows():
            best_text += f"{r.well:<25s} {r.RMSE_ft_orig:>8.1f} {r.RMSE_ft_ext:>8.1f} {r.RMSE_diff:>+8.1f}\n"
        ax.text(0.55, 0.35, best_text, transform=ax.transAxes, fontsize=9,
                fontfamily="monospace", verticalalignment="top")

        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 2: RMSE side-by-side maps
        # ============================================================
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle("RMSE Comparison (ft)", fontsize=14, fontweight="bold")

        vmax_rmse = max(v.RMSE_ft_orig.quantile(0.95), v.RMSE_ft_ext.quantile(0.95))

        for i, (col, title) in enumerate([
            ("RMSE_ft_orig", "Original (1970-2019)"),
            ("RMSE_ft_ext", "Extended (1970-2025)"),
        ]):
            ax = axes[i]
            if use_shp:
                geo_valid.plot(ax=ax, column=col, cmap="YlOrRd", vmin=0, vmax=vmax_rmse,
                              legend=True, markersize=60, edgecolor="black", linewidth=0.5,
                              legend_kwds={"label": "RMSE (ft)", "shrink": 0.6})
                if HAS_CX:
                    try:
                        cx.add_basemap(ax, source=cx.providers.Esri.WorldTopoMap, zoom=12)
                    except Exception:
                        pass
            else:
                sc = ax.scatter(v["col"], v["row"], c=v[col], cmap="YlOrRd",
                               vmin=0, vmax=vmax_rmse, s=60, edgecolor="black", linewidth=0.5)
                plt.colorbar(sc, ax=ax, label="RMSE (ft)", shrink=0.6)
                ax.set_xlim(0, 305); ax.set_ylim(193, 0); ax.set_aspect("equal")
            ax.set_title(title, fontsize=11)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 3: RMSE change map (extended - original)
        # ============================================================
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.set_title("RMSE Change: Extended minus Original (ft)\nRed = worse, Blue = better",
                     fontsize=14, fontweight="bold")

        vmax_diff = max(abs(v.RMSE_diff.quantile(0.05)), abs(v.RMSE_diff.quantile(0.95)))
        norm = TwoSlopeNorm(vmin=-vmax_diff, vcenter=0, vmax=vmax_diff)

        if use_shp:
            geo_valid.plot(ax=ax, column="RMSE_diff", cmap="RdBu_r", norm=norm,
                          legend=True, markersize=80, edgecolor="black", linewidth=0.5,
                          legend_kwds={"label": "RMSE change (ft)", "shrink": 0.6})
            if HAS_CX:
                try:
                    cx.add_basemap(ax, source=cx.providers.Esri.WorldTopoMap, zoom=12)
                except Exception:
                    pass
        else:
            sc = ax.scatter(v["col"], v["row"], c=v["RMSE_diff"], cmap="RdBu_r", norm=norm,
                           s=80, edgecolor="black", linewidth=0.5)
            plt.colorbar(sc, ax=ax, label="RMSE change (ft)", shrink=0.6)
            ax.set_xlim(0, 305); ax.set_ylim(193, 0); ax.set_aspect("equal")

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 4: ME change map
        # ============================================================
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.set_title("ME Change: Extended minus Original (ft)\nRed = more positive bias, Blue = more negative",
                     fontsize=14, fontweight="bold")

        vmax_me = max(abs(v.ME_diff.quantile(0.05)), abs(v.ME_diff.quantile(0.95)))
        norm_me = TwoSlopeNorm(vmin=-vmax_me, vcenter=0, vmax=vmax_me)

        if use_shp:
            geo_valid.plot(ax=ax, column="ME_diff", cmap="RdBu_r", norm=norm_me,
                          legend=True, markersize=80, edgecolor="black", linewidth=0.5,
                          legend_kwds={"label": "ME change (ft)", "shrink": 0.6})
            if HAS_CX:
                try:
                    cx.add_basemap(ax, source=cx.providers.Esri.WorldTopoMap, zoom=12)
                except Exception:
                    pass
        else:
            sc = ax.scatter(v["col"], v["row"], c=v["ME_diff"], cmap="RdBu_r", norm=norm_me,
                           s=80, edgecolor="black", linewidth=0.5)
            plt.colorbar(sc, ax=ax, label="ME change (ft)", shrink=0.6)
            ax.set_xlim(0, 305); ax.set_ylim(193, 0); ax.set_aspect("equal")

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 5: Scatter: Original RMSE vs Extended RMSE
        # ============================================================
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        ax = axes[0]
        ax.scatter(v.RMSE_ft_orig, v.RMSE_ft_ext, c="steelblue", s=30, edgecolor="black", linewidth=0.3)
        lim = max(v.RMSE_ft_orig.max(), v.RMSE_ft_ext.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", alpha=0.3, label="1:1 line")
        ax.set_xlabel("Original RMSE (ft)")
        ax.set_ylabel("Extended RMSE (ft)")
        ax.set_title("RMSE: Original vs Extended")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ax.scatter(v.ME_ft_orig, v.ME_ft_ext, c="steelblue", s=30, edgecolor="black", linewidth=0.3)
        lim_me = max(abs(v.ME_ft_orig).max(), abs(v.ME_ft_ext).max()) * 1.05
        ax.plot([-lim_me, lim_me], [-lim_me, lim_me], "k--", alpha=0.3)
        ax.set_xlabel("Original ME (ft)")
        ax.set_ylabel("Extended ME (ft)")
        ax.set_title("ME: Original vs Extended")
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 6: Lower Model Water Budget - Time Series
        # ============================================================
        print("  Generating water budget pages...")

        lower_in = {
            "Storage IN": "STORAGE_IN",
            "WEL IN (recharge)": "WELLS_IN",
            "UZF Recharge": "UZF_RECHARGE_IN",
            "GHB IN": "HEAD_DEP_BOUNDS_IN",
            "MNW IN": "MNW_IN",
        }
        lower_out = {
            "Storage OUT": "STORAGE_OUT",
            "WEL OUT": "WELLS_OUT",
            "GHB OUT": "HEAD_DEP_BOUNDS_OUT",
            "MNW OUT (pumping)": "MNW_OUT",
        }

        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle("Lower Model Water Budget: Calibrated vs Extended",
                     fontsize=14, fontweight="bold")

        _plot_budget_timeseries(axes[0], cal_lower_bud, ext_lower_bud,
                                {**lower_in}, "Inflows (AF/yr)")
        _plot_budget_timeseries(axes[1], cal_lower_bud, ext_lower_bud,
                                {**lower_out}, "Outflows (AF/yr)")

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 7: Lower Model Budget Bar Chart (average annual)
        # ============================================================
        cal_lower_comp = _budget_to_annual_af(cal_lower_bud, lower_in, lower_out) if len(cal_lower_bud) > 0 else {}
        ext_lower_comp = _budget_to_annual_af(ext_lower_bud, lower_in, lower_out) if len(ext_lower_bud) > 0 else {}

        fig, ax = plt.subplots(figsize=(14, 8))
        _plot_budget_comparison(ax, cal_lower_comp, ext_lower_comp,
                                "Lower Model: Average Annual Water Budget")
        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 8: Upper Model Water Budget - Time Series
        # ============================================================
        upper_in = {
            "Storage IN": "STORAGE_IN",
            "WEL IN (recharge)": "WELLS_IN",
            "Recharge (RCH)": "RECHARGE_IN",
            "Stream Leakage IN": "STREAM_LEAKAGE_IN",
            "MNW IN": "MNW_IN",
        }
        upper_out = {
            "Storage OUT": "STORAGE_OUT",
            "WEL OUT": "WELLS_OUT",
            "Drains OUT": "DRAINS_OUT",
            "Recharge OUT": "RECHARGE_OUT",
            "Stream Leakage OUT": "STREAM_LEAKAGE_OUT",
            "MNW OUT (pumping)": "MNW_OUT",
        }

        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle("Upper Model Water Budget: Calibrated vs Extended",
                     fontsize=14, fontweight="bold")

        _plot_budget_timeseries(axes[0], cal_upper_bud, ext_upper_bud,
                                {**upper_in}, "Inflows (AF/yr)")
        _plot_budget_timeseries(axes[1], cal_upper_bud, ext_upper_bud,
                                {**upper_out}, "Outflows (AF/yr)")

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 9: Upper Model Budget Bar Chart
        # ============================================================
        cal_upper_comp = _budget_to_annual_af(cal_upper_bud, upper_in, upper_out) if len(cal_upper_bud) > 0 else {}
        ext_upper_comp = _budget_to_annual_af(ext_upper_bud, upper_in, upper_out) if len(ext_upper_bud) > 0 else {}

        fig, ax = plt.subplots(figsize=(14, 8))
        _plot_budget_comparison(ax, cal_upper_comp, ext_upper_comp,
                                "Upper Model: Average Annual Water Budget")
        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGE 10: Net Budget Summary Table
        # ============================================================
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis("off")
        ax.set_title("Water Budget Summary: Average Annual Fluxes (AF/yr)",
                     fontsize=16, fontweight="bold", pad=20)

        # Build text summary
        sep = "=" * 85
        dash = "-" * 85
        header = f"{'Component':<35s} {'Calibrated':>15s} {'Extended':>15s} {'Difference':>15s}\n"
        text = f"LOWER MODEL (1978-2019 average)\n{sep}\n{header}{dash}\n"

        for name in list(lower_in.keys()) + list(lower_out.keys()):
            cal_val = cal_lower_comp.get(name, pd.Series(dtype=float))
            ext_val = ext_lower_comp.get(name, pd.Series(dtype=float))
            yr = range(1978, 2020)
            cal_avg = cal_val.loc[cal_val.index.isin(yr)].mean() if len(cal_val) > 0 else np.nan
            ext_avg = ext_val.loc[ext_val.index.isin(yr)].mean() if len(ext_val) > 0 else np.nan
            diff = ext_avg - cal_avg if not (np.isnan(cal_avg) or np.isnan(ext_avg)) else np.nan
            cal_s = f"{cal_avg:>15,.0f}" if not np.isnan(cal_avg) else f"{'N/A':>15s}"
            ext_s = f"{ext_avg:>15,.0f}" if not np.isnan(ext_avg) else f"{'N/A':>15s}"
            diff_s = f"{diff:>+15,.0f}" if not np.isnan(diff) else f"{'':>15s}"
            text += f"{name:<35s} {cal_s} {ext_s} {diff_s}\n"

        text += f"\n\nUPPER MODEL (1978-2019 average)\n{sep}\n{header}{dash}\n"

        for name in list(upper_in.keys()) + list(upper_out.keys()):
            cal_val = cal_upper_comp.get(name, pd.Series(dtype=float))
            ext_val = ext_upper_comp.get(name, pd.Series(dtype=float))
            yr = range(1978, 2020)
            cal_avg = cal_val.loc[cal_val.index.isin(yr)].mean() if len(cal_val) > 0 else np.nan
            ext_avg = ext_val.loc[ext_val.index.isin(yr)].mean() if len(ext_val) > 0 else np.nan
            diff = ext_avg - cal_avg if not (np.isnan(cal_avg) or np.isnan(ext_avg)) else np.nan
            cal_s = f"{cal_avg:>15,.0f}" if not np.isnan(cal_avg) else f"{'N/A':>15s}"
            ext_s = f"{ext_avg:>15,.0f}" if not np.isnan(ext_avg) else f"{'N/A':>15s}"
            diff_s = f"{diff:>+15,.0f}" if not np.isnan(diff) else f"{'':>15s}"
            text += f"{name:<35s} {cal_s} {ext_s} {diff_s}\n"

        ax.text(0.03, 0.92, text, transform=ax.transAxes, fontsize=9,
                fontfamily="monospace", va="top")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGES 11+: Per-well hydrographs (with location inset)
        # ============================================================
        print("  Plotting per-well hydrographs...")

        # Sort by RMSE difference (worst degradation first)
        plot_wells = valid.sort_values("RMSE_diff", ascending=False)["well"].tolist()

        # Pre-build location data for inset maps
        all_well_locs = well_locs.copy()

        for page_start in range(0, len(plot_wells), 3):
            page_wells = plot_wells[page_start:page_start + 3]
            n_wells = len(page_wells)

            fig = plt.figure(figsize=(16, 4.5 * n_wells))
            fig.suptitle(
                "Hydrograph Comparison: Original (blue) vs Extended (red dashed) vs Observed (circles)",
                fontsize=12, fontweight="bold",
            )

            for i, well in enumerate(page_wells):
                # GridSpec: hydrograph (wide) + location inset (narrow)
                gs = GridSpec(1, 2, width_ratios=[5, 1.2],
                              left=0.05, right=0.97,
                              bottom=1 - (i + 1) / n_wells + 0.06 / n_wells,
                              top=1 - i / n_wells - 0.06 / n_wells,
                              wspace=0.08)

                ax = fig.add_subplot(gs[0])
                ax_map = fig.add_subplot(gs[1])

                # Find best layer column
                col_orig = f"{well}_Lay1"
                col_ext = f"{well}_Lay1"
                if col_orig not in orig_sim.columns:
                    continue

                # Original sim
                os_series = orig_sim[col_orig].copy()
                os_series = os_series.loc[os_series > -9000]
                ax.plot(os_series.index, os_series.values, "-", color="navy",
                        linewidth=1, label="Original (2021 cal)", zorder=2)

                # Extended sim
                if col_ext in ext_sim.columns:
                    es = ext_sim[col_ext].copy()
                    es = es.loc[es > -9000]
                    ax.plot(es.index, es.values, "--", color="red",
                            linewidth=1, label="Extended", zorder=2)

                # Observed
                obs_w = obs_raw.loc[obs_raw.targetname == well].set_index("datetime")["head_ft"]
                if len(obs_w) > 0:
                    ax.scatter(obs_w.index, obs_w.values, facecolors="none",
                              edgecolors="green", s=15, linewidths=0.6,
                              label="Observed", zorder=3)

                # Stats annotation
                well_stats = valid.loc[valid.well == well]
                if len(well_stats) > 0:
                    ws = well_stats.iloc[0]
                    stats_text = (f"RMSE: {ws.RMSE_ft_orig:.0f} -> {ws.RMSE_ft_ext:.0f} ft "
                                 f"({ws.RMSE_diff:+.0f})")
                    ax.text(0.01, 0.95, stats_text, transform=ax.transAxes, fontsize=8,
                           fontfamily="monospace", va="top",
                           bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

                ax.set_title(well, fontsize=10, fontweight="bold")
                ax.set_ylabel("Head (ft)", fontsize=8)
                ax.legend(fontsize=7, loc="lower left")
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

                # ---- Location inset map ----
                # Show ibound outline + all wells (gray) + this well (red)
                active_r, active_c = np.where(ibound > 0)
                ax_map.scatter(active_c, active_r, c="lightblue", s=0.05,
                               alpha=0.3, rasterized=True)

                # All observation wells
                for _, wrow in all_well_locs.iterrows():
                    ax_map.plot(wrow["col"], wrow["row"], ".",
                                color="gray", markersize=1.5)

                # This well highlighted
                wl = all_well_locs.loc[all_well_locs.targetname == well]
                if len(wl) > 0:
                    wr = wl.iloc[0]
                    ax_map.plot(wr["col"], wr["row"], "s", color="red",
                                markersize=8, markeredgecolor="black",
                                markeredgewidth=0.5, zorder=5)
                    ax_map.annotate(
                        well.split("E")[-1][:8],
                        (wr["col"], wr["row"]),
                        fontsize=6, fontweight="bold",
                        xytext=(4, -8), textcoords="offset points",
                    )

                ax_map.set_xlim(0, 305)
                ax_map.set_ylim(193, 0)
                ax_map.set_aspect("equal")
                ax_map.set_title("Location", fontsize=8)
                ax_map.tick_params(labelsize=5)
                ax_map.set_xlabel("Col", fontsize=6)
                ax_map.set_ylabel("Row", fontsize=6)

            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"\nPDF saved: {output_pdf}")
    print(f"  {len(valid)} wells compared")
    print(f"  Original mean RMSE: {valid.RMSE_ft_orig.mean():.1f} ft")
    print(f"  Extended mean RMSE: {valid.RMSE_ft_ext.mean():.1f} ft")


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    make_comparison_pdf()
