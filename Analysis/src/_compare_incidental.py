"""
One-off comparison of incidental return flows between calibrated and extended models.
Excludes: Underflows, Thomas&Harder, Noble Creek, Beaumont areal (T&H shapefile).
Uses both the WEL CSV inputs and the pipeline output CSVs.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import os

os.chdir(Path(__file__).parent.parent)

AF_TO_M3 = 1233.48184

# =====================================================================
# Load data
# =====================================================================
cal = pd.read_csv("pumping/gsp model/2021 calibrated model/upper.wel.csv", parse_dates=["date"])
cal["year"] = cal.date.dt.year
cal["days"] = cal.date.dt.days_in_month
cal_rch = cal.loc[(cal.flux > 0) & ~cal.tag.isin(["Underflows", "Thomas&Harder"])].copy()
cal_rch["af"] = cal_rch["flux"] * cal_rch["days"] / AF_TO_M3

ext = pd.read_csv("recharge_returnflows/output/incidental_recharge_records.csv", parse_dates=["date"])
ext["year"] = ext.date.dt.year
ext["days"] = ext.date.dt.days_in_month
ext["af"] = ext["flux_m3d"] * ext["days"] / AF_TO_M3

# =====================================================================
# Tag mapping: calibrated tag -> extended source name
# =====================================================================
tag_map = {
    "BanningWWTP":               "BanningWWTP",
    "BanningCanyonFlume":        "BanningCanyonFlume",
    "BanningHeight":             "BanningBench",
    "RetrunFlow_Hatched_East":   "BanningRF",
    "RetrunFlow_Hatched_Middle": "CabazonRF",
    "RetrunFlow_Hatched_West":   "ReturnFlows_HatchedWest",
    "Cabazon":                   "Cabazon",
    "MSWD":                      "MSWD",
    "MorongoSeptic":             "MorongoSeptic",
    "MorongoWWTP":               "MorongoWWTP",
    "RobertsonsReadyMix":        "RobertsonsReadyMix",
}

# Normalize calibrated tags to extended names
cal_rch["source"] = cal_rch["tag"].map(tag_map)

# Annual by source
cal_annual = cal_rch.groupby(["year", "source"])["af"].sum().reset_index()
ext_annual = ext.groupby(["year", "source"])["af"].sum().reset_index()

# All sources
all_sources = sorted(set(cal_annual.source.unique()) | set(ext_annual.source.unique()))

# =====================================================================
# Generate comparison PDF
# =====================================================================
output_pdf = Path("observations/head/incidental_recharge_comparison.pdf")
output_pdf.parent.mkdir(parents=True, exist_ok=True)

with PdfPages(str(output_pdf)) as pdf:

    # PAGE 1: Summary table
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis("off")
    ax.set_title(
        "Incidental Return Flow Comparison: Calibrated vs Extended (1970-2019)\n"
        "Excludes Underflows, Thomas&Harder, Noble Creek",
        fontsize=14, fontweight="bold", pad=20,
    )

    sep = "=" * 90
    dash = "-" * 90
    text = (
        f"Tag Mapping (Calibrated -> Extended)\n{sep}\n"
        f"{'Calibrated Tag':<30s} {'Extended Source':<25s} {'Cal AF/yr':>12s} {'Ext AF/yr':>12s} {'Ratio':>8s}\n"
        f"{dash}\n"
    )
    for cal_tag, ext_src in sorted(tag_map.items(), key=lambda x: x[1]):
        c_data = cal_annual.loc[(cal_annual.source == ext_src) & (cal_annual.year <= 2019)]
        e_data = ext_annual.loc[(ext_annual.source == ext_src) & (ext_annual.year <= 2019)]
        cal_avg = c_data.groupby("year")["af"].sum().mean() if len(c_data) > 0 else 0
        ext_avg = e_data.groupby("year")["af"].sum().mean() if len(e_data) > 0 else 0
        ratio = ext_avg / cal_avg if cal_avg > 0 else float("nan")
        text += f"{cal_tag:<30s} {ext_src:<25s} {cal_avg:>12,.0f} {ext_avg:>12,.0f} {ratio:>8.3f}\n"

    # Totals
    cal_total = cal_annual.loc[cal_annual.year <= 2019].groupby("year")["af"].sum().mean()
    ext_total = ext_annual.loc[ext_annual.year <= 2019].groupby("year")["af"].sum().mean()
    text += f"{dash}\n{'TOTAL':<30s} {'':25s} {cal_total:>12,.0f} {ext_total:>12,.0f} {ext_total/cal_total:>8.3f}\n"

    text += (
        f"\n\nNote: Cell counts differ because calibrated CSV has deduplicated row/col\n"
        f"while extended pipeline preserves master_cell_lookup.csv (multiple cells per tag).\n"
        f"Volume totals should match if source data is identical."
    )

    ax.text(0.03, 0.82, text, transform=ax.transAxes, fontsize=10,
            fontfamily="monospace", va="top")
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 2: Stacked area - both models side by side
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle("Incidental Return Flows by Source (AF/yr)", fontsize=14, fontweight="bold")

    for i, (data, label, yr_max) in enumerate([
        (cal_annual, "Calibrated (upper.wel.csv)", 2019),
        (ext_annual, "Extended (incidental_recharge_records.csv)", 2025),
    ]):
        ax = axes[i]
        pivot = data.loc[data.year <= yr_max].pivot(index="year", columns="source", values="af").fillna(0)
        pivot = pivot[sorted(pivot.columns)]
        pivot.plot.area(ax=ax, stacked=True, alpha=0.7, linewidth=0.5)
        ax.set_title(label)
        ax.set_ylabel("AF/yr")
        ax.legend(fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left")
        ax.grid(True, alpha=0.3)
        if yr_max > 2019:
            ax.axvline(2019.5, color="red", ls="--", alpha=0.5)

    fig.tight_layout(rect=[0, 0, 0.82, 0.94])
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 3: Per-source comparison (overlay on same axes)
    n_src = len(all_sources)
    n_cols = 3
    n_rows = (n_src + n_cols - 1) // n_cols
    fig, axes_arr = plt.subplots(n_rows, n_cols, figsize=(16, 3.5 * n_rows))
    fig.suptitle(
        "Per-Source Comparison: Calibrated (blue) vs Extended (red dashed), AF/yr",
        fontsize=13, fontweight="bold",
    )
    axes_flat = axes_arr.flatten()

    for j, src in enumerate(sorted(all_sources)):
        ax = axes_flat[j]
        # Calibrated
        c = cal_annual.loc[cal_annual.source == src].set_index("year")["af"]
        if len(c) > 0:
            ax.plot(c.index, c.values, "b-", linewidth=1.2, label="Calibrated")
        # Extended (overlap period)
        e = ext_annual.loc[(ext_annual.source == src) & (ext_annual.year <= 2019)].set_index("year")["af"]
        if len(e) > 0:
            ax.plot(e.index, e.values, "r--", linewidth=1.2, label="Extended")
        # Extended (post-2019)
        e2 = ext_annual.loc[(ext_annual.source == src) & (ext_annual.year > 2019)].set_index("year")["af"]
        if len(e2) > 0:
            ax.plot(e2.index, e2.values, "r--", linewidth=1.2, alpha=0.5)
            ax.axvline(2019.5, color="gray", ls=":", alpha=0.5)

        # Compute ratio
        if len(c) > 0 and len(e) > 0:
            common = sorted(set(c.index) & set(e.index))
            if len(common) > 5:
                ratio = e.loc[common].sum() / c.loc[common].sum()
                ax.text(
                    0.02, 0.95, f"Ratio: {ratio:.4f}", transform=ax.transAxes,
                    fontsize=8, va="top", fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
                )

        ax.set_title(src, fontsize=9, fontweight="bold")
        ax.set_ylabel("AF/yr", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.2)
        if j == 0:
            ax.legend(fontsize=7)

    for j in range(len(all_sources), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 4: Annual totals overlay
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title(
        "Total Incidental Return Flows (all sources, AF/yr)\n"
        "Excludes Underflows, T&H, Noble Creek",
        fontsize=13, fontweight="bold",
    )
    cal_tot = cal_annual.groupby("year")["af"].sum()
    ext_tot = ext_annual.groupby("year")["af"].sum()
    ax.plot(cal_tot.index, cal_tot.values, "b-", linewidth=2, label="Calibrated (upper.wel.csv)")
    ax.plot(ext_tot.index, ext_tot.values, "r--", linewidth=2, label="Extended (pipeline)")
    ax.axvline(2019.5, color="gray", ls=":", alpha=0.5)
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    cal_mean = cal_tot.loc[cal_tot.index <= 2019].mean()
    ext_mean = ext_tot.loc[ext_tot.index <= 2019].mean()
    ax.text(
        0.02, 0.05,
        f"1970-2019 avg:  Cal = {cal_mean:,.0f}  |  Ext = {ext_mean:,.0f}  |  Ratio = {ext_mean/cal_mean:.4f}",
        transform=ax.transAxes, fontsize=10, fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )
    fig.tight_layout()
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 5: Year-by-year difference and ratio
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    common_yrs = sorted(set(cal_tot.index) & set(ext_tot.index))
    diff = ext_tot.loc[common_yrs] - cal_tot.loc[common_yrs]

    ax = axes[0]
    colors = ["green" if d >= 0 else "red" for d in diff.values]
    ax.bar(diff.index, diff.values, color=colors, alpha=0.7, edgecolor="black", linewidth=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Difference (AF/yr)")
    ax.set_title("Extended minus Calibrated: Annual Total Difference")
    ax.grid(True, alpha=0.2)
    pct = diff.mean() / cal_tot.loc[common_yrs].mean() * 100
    ax.text(
        0.02, 0.95, f"Mean diff: {diff.mean():+.0f} AF/yr ({pct:+.1f}%)",
        transform=ax.transAxes, fontsize=9, va="top", fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
    )

    ax = axes[1]
    ratio_ts = ext_tot.loc[common_yrs] / cal_tot.loc[common_yrs]
    ax.plot(ratio_ts.index, ratio_ts.values, "ko-", markersize=3, linewidth=1)
    ax.axhline(1.0, color="red", ls="--", alpha=0.5)
    ax.set_ylabel("Ratio (Extended / Calibrated)")
    ax.set_title("Annual Ratio")
    ax.set_ylim(max(0.90, ratio_ts.min() - 0.02), min(1.10, ratio_ts.max() + 0.02))
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 6: Direct WEL file comparison (read actual package files)
    # Parse the WEL files themselves to verify what MODFLOW actually reads
    print("  Parsing WEL package files directly...")

    def parse_wel_file_annual(wel_path):
        """Read a MODFLOW WEL file and sum positive/negative fluxes per SP."""
        import flopy
        wel_path = str(wel_path)
        records = []
        sp = -1
        with open(wel_path) as f:
            lines = f.readlines()

        # Line 0: comment (#)
        # Line 1: MXACTW  IWELCB
        # Then repeating: ITMP line, then ITMP data lines
        i = 0
        # Skip comment lines and the header line
        while i < len(lines) and (lines[i].strip().startswith("#") or i == 0):
            i += 1
        # Skip MXACTW IWELCB header
        i += 1

        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("#"):
                i += 1
                continue
            # ITMP line: first token is an integer
            parts = line.split()
            try:
                itmp = int(parts[0])
            except (ValueError, IndexError):
                i += 1
                continue
            sp += 1
            i += 1
            if itmp <= 0:
                continue
            pos_sum = 0.0
            neg_sum = 0.0
            count = 0
            while count < itmp and i < len(lines):
                wline = lines[i].strip()
                if not wline or wline.startswith("#"):
                    i += 1
                    continue
                wparts = wline.split()
                if len(wparts) >= 4:
                    try:
                        flux = float(wparts[3])
                        if flux > 0:
                            pos_sum += flux
                        else:
                            neg_sum += flux
                        count += 1
                    except ValueError:
                        pass
                i += 1
            records.append({"sp": sp, "pos_flux_m3d": pos_sum, "neg_flux_m3d": neg_sum})

        if not records:
            return pd.DataFrame(columns=["sp", "pos_flux_m3d", "neg_flux_m3d",
                                         "date", "year", "days", "pos_af", "neg_af"])
        df = pd.DataFrame(records)
        ms = pd.Timestamp("1970-01-01")
        df["date"] = pd.to_datetime([ms + pd.DateOffset(months=int(s)) for s in df["sp"]])
        df["year"] = df.date.dt.year
        df["days"] = df.date.dt.days_in_month
        df["pos_af"] = df["pos_flux_m3d"] * df["days"] / AF_TO_M3
        df["neg_af"] = df["neg_flux_m3d"].abs() * df["days"] / AF_TO_M3
        print(f"    {wel_path}: {len(df)} SPs, pos_af avg={df.pos_af.mean():.0f}")
        return df

    cal_upper_wel = parse_wel_file_annual("models/calibration/2021 calibrated model/upper/Wel_Upper_8_10_2021.wel")
    ext_upper_wel = parse_wel_file_annual("models/calibration/2021 extended model/upper/WEL_extended.wel")

    cal_lower_wel = parse_wel_file_annual("models/calibration/2021 calibrated model/lower/Wel_Lower_8_10_2021.wel")
    ext_lower_wel = parse_wel_file_annual("models/calibration/2021 extended model/lower/WEL_extended.wel")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Direct WEL Package File Comparison (positive = recharge, AF/yr)",
                 fontsize=14, fontweight="bold")

    # Upper positive (recharge)
    ax = axes[0, 0]
    cal_u = cal_upper_wel.groupby("year")["pos_af"].sum()
    ext_u = ext_upper_wel.groupby("year")["pos_af"].sum()
    ax.plot(cal_u.index, cal_u.values, "b-", linewidth=1.5, label="Calibrated")
    ax.plot(ext_u.index, ext_u.values, "r--", linewidth=1.5, label="Extended")
    ax.set_title("Upper WEL: Positive Flux (Recharge)")
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axvline(2019.5, color="gray", ls=":", alpha=0.5)

    # Upper negative (pumping from WEL, if any)
    ax = axes[0, 1]
    cal_un = cal_upper_wel.groupby("year")["neg_af"].sum()
    ext_un = ext_upper_wel.groupby("year")["neg_af"].sum()
    ax.plot(cal_un.index, cal_un.values, "b-", linewidth=1.5, label="Calibrated")
    ax.plot(ext_un.index, ext_un.values, "r--", linewidth=1.5, label="Extended")
    ax.set_title("Upper WEL: Negative Flux (if any)")
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Lower positive (recharge = underflows + T&H)
    ax = axes[1, 0]
    cal_l = cal_lower_wel.groupby("year")["pos_af"].sum()
    ext_l = ext_lower_wel.groupby("year")["pos_af"].sum()
    ax.plot(cal_l.index, cal_l.values, "b-", linewidth=1.5, label="Calibrated")
    ax.plot(ext_l.index, ext_l.values, "r--", linewidth=1.5, label="Extended")
    ax.set_title("Lower WEL: Positive Flux (Underflows + T&H)")
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.axvline(2019.5, color="gray", ls=":", alpha=0.5)

    # Lower negative
    ax = axes[1, 1]
    cal_ln = cal_lower_wel.groupby("year")["neg_af"].sum()
    ext_ln = ext_lower_wel.groupby("year")["neg_af"].sum()
    ax.plot(cal_ln.index, cal_ln.values, "b-", linewidth=1.5, label="Calibrated")
    ax.plot(ext_ln.index, ext_ln.values, "r--", linewidth=1.5, label="Extended")
    ax.set_title("Lower WEL: Negative Flux (if any)")
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

    # PAGE 7: Upper WEL recharge breakdown - Cal includes T&H + underflows
    # but extended separates those into Beaumont pipeline. Show what's in each.
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title(
        "Upper WEL Positive Flux: What MODFLOW Actually Reads\n"
        "Cal = incidental + T&H + underflows | Ext = incidental + Beaumont areal + underflows",
        fontsize=12, fontweight="bold",
    )
    ax.plot(cal_u.index, cal_u.values, "b-", linewidth=2, label="Calibrated WEL file (total positive)")
    ax.plot(ext_u.index, ext_u.values, "r--", linewidth=2, label="Extended WEL file (total positive)")

    # Overlay just the incidental portion from CSVs
    ax.plot(cal_tot.index, cal_tot.values, "b:", linewidth=1, alpha=0.7,
            label="Cal incidental only (from CSV)")
    ext_incid_only = ext_tot.loc[ext_tot.index <= 2019]
    ax.plot(ext_incid_only.index, ext_incid_only.values, "r:", linewidth=1, alpha=0.7,
            label="Ext incidental only (from CSV)")

    ax.axvline(2019.5, color="gray", ls=":", alpha=0.5)
    ax.set_ylabel("AF/yr")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pdf.savefig(fig, dpi=150)
    plt.close(fig)

print(f"\nPDF saved: {output_pdf}")
print()

# Print final summary
print("=== SUMMARY: Tag-by-tag ratios (1970-2019) ===")
for src in sorted(all_sources):
    c = cal_annual.loc[(cal_annual.source == src) & (cal_annual.year <= 2019)].groupby("year")["af"].sum()
    e = ext_annual.loc[(ext_annual.source == src) & (ext_annual.year <= 2019)].groupby("year")["af"].sum()
    common = sorted(set(c.index) & set(e.index))
    if len(common) > 0:
        ratio = e.loc[common].sum() / c.loc[common].sum() if c.loc[common].sum() > 0 else float("nan")
        print(f"  {src:<25s}: ratio = {ratio:.4f}  (cal avg = {c.mean():>8,.0f}, ext avg = {e.mean():>8,.0f})")
