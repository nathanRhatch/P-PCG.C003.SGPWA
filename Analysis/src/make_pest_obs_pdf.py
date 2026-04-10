"""
make_pest_obs_pdf.py - Visualize all 4 PEST observation groups
===============================================================
Generates a multi-page PDF showing simulated vs observed data for each
observation group using the calibrated model results.

Pages:
  1. Summary stats table
  2-3. Direct heads (sample wells)
  4-5. Head trends (dh/dt)
  6-7. Rolling averages (12/36/60 month)
  8-9. Lateral head differences (well pairs)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from pest_observations import (
    extract_sim_heads, extract_head_trends, extract_rolling_avg_heads,
    extract_lateral_diffs, compute_observed_head_trends,
    compute_observed_rolling_avg, compute_observed_lateral_diffs,
    LATERAL_PAIRS,
)


def _draw_basin_inset(ax_inset, ibound, lookup, highlight_wells, highlight_color="red"):
    """Draw a small basin context map with highlighted well(s)."""
    active_r, active_c = np.where(ibound > 0)
    ax_inset.scatter(active_c, active_r, c="lightblue", s=0.02, alpha=0.3, rasterized=True)
    # All obs wells as gray dots
    for _, wrow in lookup.iterrows():
        ax_inset.plot(wrow["col"], wrow["row"], ".", color="gray", markersize=0.5)
    # Highlighted wells
    for well, color, marker in highlight_wells:
        wl = lookup.loc[lookup.targetname == well]
        if len(wl) > 0:
            ax_inset.plot(int(wl.iloc[0]["col"]), int(wl.iloc[0]["row"]),
                         marker, color=color, markersize=5, markeredgecolor="black",
                         markeredgewidth=0.3, zorder=5)
    ax_inset.set_xlim(0, 305)
    ax_inset.set_ylim(193, 0)
    ax_inset.set_aspect("equal")
    ax_inset.set_xticks([])
    ax_inset.set_yticks([])
    for spine in ax_inset.spines.values():
        spine.set_linewidth(0.5)


def make_pest_obs_pdf(
    ws: Path = Path("models/calibration/2021 calibrated model/lower"),
    obs_csv: Path = Path("observations/head/usgs_observed_head_raw.csv"),
    lookup_csv: Path = Path("observations/head/head_lookup_rowcol.csv"),
    ibound_path: Path = Path("models/calibration/2021 calibrated model/lower/Model_arrays/IboundLay1.txt"),
    output_pdf: Path = Path("observations/head/pest_observation_groups.pdf"),
):
    ws = Path(ws)
    output_pdf = Path(output_pdf)

    # Ensure sim_head.csv exists
    sim_path = ws / "sim_head.csv"
    if not sim_path.exists():
        extracted = ws / "sim_head_extracted.csv"
        if extracted.exists():
            import shutil
            shutil.copy2(extracted, sim_path)

    # Load ibound for basin outline in insets
    ibound_path = Path(ibound_path)
    ibound = np.loadtxt(ibound_path) if ibound_path.exists() else np.ones((193, 305))

    # Compute all groups
    print("Computing simulated observation groups...")
    sim_heads = extract_sim_heads(str(ws))
    sim_trends = extract_head_trends(str(ws))
    sim_ravg = extract_rolling_avg_heads(str(ws))
    sim_ldiff = extract_lateral_diffs(str(ws))

    print("Computing observed observation groups...")
    obs_raw = pd.read_csv(obs_csv, parse_dates=["datetime"])
    obs_raw = obs_raw.loc[obs_raw.head_ft > -9000]
    lookup = pd.read_csv(lookup_csv)

    obs_trends = compute_observed_head_trends(obs_csv, lookup_csv)
    obs_ravg = compute_observed_rolling_avg(obs_csv, lookup_csv)
    obs_ldiff = compute_observed_lateral_diffs(obs_csv)

    # Get well names that are in sim (active cells only)
    sim_wells = sorted(set(c.rsplit("_Lay", 1)[0] for c in sim_heads.columns))
    # Filter to wells with observations
    obs_wells = sorted(set(obs_raw.targetname.unique()) & set(sim_wells))

    print(f"Active sim wells: {len(sim_wells)}")
    print(f"Wells with obs overlap: {len(obs_wells)}")

    with PdfPages(str(output_pdf)) as pdf:

        # ============================================================
        # PAGE 1: Summary
        # ============================================================
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis("off")
        ax.set_title("PEST Observation Group Summary\n(2021 Calibrated Lower Model)", fontsize=16, fontweight="bold", pad=20)

        summary_text = (
            f"Observation Group Configuration\n"
            f"{'='*50}\n\n"
            f"Group 1: Direct Heads (simhead) -- 35% phi\n"
            f"  Sim wells: {len(sim_wells)}, Wells with obs: {len(obs_wells)}\n"
            f"  Sim period: {sim_heads.index.min().strftime('%Y-%m')} to {sim_heads.index.max().strftime('%Y-%m')}\n\n"
            f"Group 2: Head Trends dh/dt (head_trend) -- 20% phi\n"
            f"  Sim wells: {sim_trends.shape[1]}, Obs wells: {obs_trends.shape[1]}\n"
            f"  Years: {sim_trends.shape[0]} sim, {obs_trends.shape[0]} obs\n\n"
            f"Group 3: Rolling Averages (rolling_avg) -- 20% phi\n"
            f"  Windows: 12, 36, 60 months (sampled quarterly)\n"
            f"  Sim columns: {sim_ravg.shape[1]}, Obs columns: {obs_ravg.shape[1]}\n\n"
            f"Group 4: Lateral Diffs (lateral_diff) -- 25% phi\n"
            f"  Well pairs: {len(LATERAL_PAIRS)}\n"
            f"  Active in sim: {sim_ldiff.shape[1]}, Active in obs: {obs_ldiff.shape[1]}\n"
        )
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
                fontfamily="monospace", verticalalignment="top")
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ============================================================
        # PAGES 2+: Direct Heads (sample of wells with best overlap)
        # ============================================================
        print("  Plotting direct heads...")
        # Pick wells with most observation overlap
        well_obs_counts = {}
        for w in obs_wells:
            col = f"{w}_Lay1"
            if col not in sim_heads.columns:
                continue
            n = len(obs_raw.loc[obs_raw.targetname == w])
            well_obs_counts[w] = n
        top_wells = sorted(well_obs_counts, key=well_obs_counts.get, reverse=True)

        # Plot 6 wells per page with location insets
        for page_start in range(0, min(len(top_wells), 30), 6):
            page_wells = top_wells[page_start:page_start + 6]
            fig, axes = plt.subplots(3, 2, figsize=(16, 12))
            fig.suptitle("Group 1: Direct Heads (simhead)", fontsize=14, fontweight="bold")
            axes = axes.flatten()

            for i, well in enumerate(page_wells):
                ax = axes[i]
                col = f"{well}_Lay1"
                sim_s = sim_heads[col].loc[sim_heads[col] > -9000]
                obs_w = obs_raw.loc[obs_raw.targetname == well].set_index("datetime")["head_ft"]

                ax.plot(sim_s.index, sim_s.values, "-", color="navy", linewidth=0.8, label="Sim")
                ax.scatter(obs_w.index, obs_w.values, facecolors="none", edgecolors="red",
                          s=15, linewidths=0.6, label="Obs", zorder=3)
                ax.set_title(well, fontsize=9, fontweight="bold")
                ax.set_ylabel("Head (ft)", fontsize=8)
                ax.legend(fontsize=7, loc="lower left")
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

                # Inset map
                inset = ax.inset_axes([0.82, 0.6, 0.17, 0.35])
                _draw_basin_inset(inset, ibound, lookup, [(well, "red", "s")])

            for j in range(len(page_wells), 6):
                axes[j].axis("off")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

        # ============================================================
        # PAGES: Head Trends (dh/dt)
        # ============================================================
        print("  Plotting head trends...")
        common_trend_wells = sorted(set(sim_trends.columns) & set(obs_trends.columns))

        for page_start in range(0, min(len(common_trend_wells), 18), 6):
            page_wells = common_trend_wells[page_start:page_start + 6]
            fig, axes = plt.subplots(3, 2, figsize=(16, 12))
            fig.suptitle("Group 2: Head Trends dh/dt (ft/yr)", fontsize=14, fontweight="bold")
            axes = axes.flatten()

            for i, well in enumerate(page_wells):
                ax = axes[i]
                sim_t = sim_trends[well].dropna()
                obs_t = obs_trends[well].dropna() if well in obs_trends.columns else pd.Series(dtype=float)

                ax.plot(sim_t.index, sim_t.values, "s-", color="navy", markersize=3, linewidth=0.8, label="Sim")
                if len(obs_t) > 0:
                    ax.scatter(obs_t.index, obs_t.values, facecolors="none", edgecolors="red",
                              s=25, linewidths=0.8, label="Obs", zorder=3)
                ax.axhline(0, color="gray", ls="--", alpha=0.3)
                ax.set_title(well, fontsize=9, fontweight="bold")
                ax.set_ylabel("dh/dt (ft/yr)", fontsize=8)
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

            for j in range(len(page_wells), 6):
                axes[j].axis("off")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

        # ============================================================
        # PAGES: Rolling Averages
        # ============================================================
        print("  Plotting rolling averages...")
        # Pick wells with obs data for all 3 windows
        ravg_wells = set()
        for c in sim_ravg.columns:
            well = c.rsplit("_r", 1)[0]
            if well in obs_wells:
                ravg_wells.add(well)
        ravg_wells = sorted(ravg_wells)

        for page_start in range(0, min(len(ravg_wells), 12), 4):
            page_wells = ravg_wells[page_start:page_start + 4]
            fig, axes = plt.subplots(4, 1, figsize=(16, 14))
            fig.suptitle("Group 3: Rolling Average Heads", fontsize=14, fontweight="bold")

            for i, well in enumerate(page_wells):
                ax = axes[i]
                colors = {"12": "steelblue", "36": "navy", "60": "darkred"}

                for window in [12, 36, 60]:
                    sim_col = f"{well}_r{window}m"
                    obs_col = f"{well}_r{window}m"

                    if sim_col in sim_ravg.columns:
                        sim_s = sim_ravg[sim_col].dropna()
                        ax.plot(sim_s.index, sim_s.values, "-", color=colors[str(window)],
                               linewidth=1, label=f"Sim {window}mo", alpha=0.8)

                    if obs_col in obs_ravg.columns:
                        obs_s = obs_ravg[obs_col].dropna()
                        ax.scatter(obs_s.index, obs_s.values, facecolors="none",
                                  edgecolors=colors[str(window)], s=15, linewidths=0.6,
                                  label=f"Obs {window}mo", alpha=0.7)

                ax.set_title(well, fontsize=9, fontweight="bold")
                ax.set_ylabel("Head (ft)", fontsize=8)
                ax.legend(fontsize=7, ncol=3, loc="lower left")
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

                # Inset map
                inset = ax.inset_axes([0.85, 0.6, 0.14, 0.35])
                _draw_basin_inset(inset, ibound, lookup, [(well, "red", "s")])

            fig.tight_layout(rect=[0, 0, 1, 0.95])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

        # ============================================================
        # PAGES: Lateral Diffs
        # ============================================================
        print("  Plotting lateral diffs...")
        active_pairs = [desc for _, _, desc in LATERAL_PAIRS if desc in sim_ldiff.columns]

        # 3 pairs per page (more room for inset)
        for page_start in range(0, len(active_pairs), 3):
            page_pairs = active_pairs[page_start:page_start + 3]
            fig = plt.figure(figsize=(16, 4.5 * len(page_pairs)))
            fig.suptitle("Group 4: Lateral Head Differences (well pairs)", fontsize=14, fontweight="bold")

            for i, desc in enumerate(page_pairs):
                # Main time series axis (left 80%)
                ax = fig.add_axes([0.05, 1 - (i + 1) / len(page_pairs) + 0.03,
                                   0.72, 0.85 / len(page_pairs)])

                sim_d = sim_ldiff[desc].dropna() if desc in sim_ldiff.columns else pd.Series(dtype=float)
                obs_d = obs_ldiff[desc].dropna() if desc in obs_ldiff.columns else pd.Series(dtype=float)

                pair_info = next((a, b, d) for a, b, d in LATERAL_PAIRS if d == desc)

                if len(sim_d) > 0:
                    ax.plot(sim_d.index, sim_d.values, "-", color="navy", linewidth=0.8, label="Sim")
                if len(obs_d) > 0:
                    ax.scatter(obs_d.index, obs_d.values, facecolors="none", edgecolors="red",
                              s=20, linewidths=0.8, label="Obs", zorder=3)
                ax.axhline(0, color="gray", ls="--", alpha=0.3)
                n_obs = len(obs_d)
                ax.set_title(f"{desc}  (n={n_obs} obs)", fontsize=9, fontweight="bold")
                ax.set_ylabel("Head diff (ft)", fontsize=8)
                ax.legend(fontsize=7, loc="upper left")
                ax.grid(True, alpha=0.2)
                ax.tick_params(labelsize=7)

                # Location inset (right side) showing both wells + connecting line
                ax_inset = fig.add_axes([0.80, 1 - (i + 1) / len(page_pairs) + 0.03,
                                         0.18, 0.85 / len(page_pairs)])
                active_r, active_c = np.where(ibound > 0)
                ax_inset.scatter(active_c, active_r, c="lightblue", s=0.02, alpha=0.3, rasterized=True)
                for _, wrow in lookup.iterrows():
                    ax_inset.plot(wrow["col"], wrow["row"], ".", color="gray", markersize=0.5)

                # Plot the two wells and a line between them
                w_a, w_b = pair_info[0], pair_info[1]
                lk_a = lookup.loc[lookup.targetname == w_a]
                lk_b = lookup.loc[lookup.targetname == w_b]
                if len(lk_a) > 0 and len(lk_b) > 0:
                    ca, ra = int(lk_a.iloc[0]["col"]), int(lk_a.iloc[0]["row"])
                    cb, rb = int(lk_b.iloc[0]["col"]), int(lk_b.iloc[0]["row"])
                    ax_inset.plot([ca, cb], [ra, rb], "-", color="orange", linewidth=1.5, zorder=4)
                    ax_inset.plot(ca, ra, "s", color="blue", markersize=5,
                                markeredgecolor="black", markeredgewidth=0.3, zorder=5)
                    ax_inset.plot(cb, rb, "D", color="red", markersize=5,
                                markeredgecolor="black", markeredgewidth=0.3, zorder=5)
                    ax_inset.annotate("W", (ca, ra), fontsize=6, fontweight="bold",
                                     color="blue", xytext=(-8, -8), textcoords="offset points")
                    ax_inset.annotate("E", (cb, rb), fontsize=6, fontweight="bold",
                                     color="red", xytext=(3, -8), textcoords="offset points")

                ax_inset.set_xlim(0, 305)
                ax_inset.set_ylim(193, 0)
                ax_inset.set_aspect("equal")
                ax_inset.set_xticks([])
                ax_inset.set_yticks([])
                for spine in ax_inset.spines.values():
                    spine.set_linewidth(0.5)

            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"\nPDF saved: {output_pdf}")


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    make_pest_obs_pdf()
