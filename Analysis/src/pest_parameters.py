"""
pest_parameters.py - PEST++IES parameter definition and visualization
======================================================================
Defines all adjustable parameters for the SGP model history matching,
loads base (calibrated) values, and generates summary PDF.

Parameter groups (~41 total):
  Lower model:
    - Kh multiplier per layer (3)
    - Vka multiplier per layer (3)
    - HFB fault conductivity per zone (18)
    - GHB conductance scale (1)
    - GHB head offset (1 constant + temporal)
    - UZF scaling factor (1)
    - UZF vertical K multiplier (1)
  Upper model:
    - RCH scaling factor (1)
    - SFR inflow multiplier per group (6)
    - SFR streambed conductance per group (6)

Usage:
    python src/pest_parameters.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from pathlib import Path


# ============================================================
# Parameter Definitions
# ============================================================

def define_parameters() -> pd.DataFrame:
    """
    Define all PEST parameters with name, group, bounds, transform, and base value.
    Returns a DataFrame that serves as the master parameter inventory.
    """
    rows = []

    def _add(name, group, model, transform, lb, ub, base, description):
        rows.append({
            "name": name, "group": group, "model": model,
            "transform": transform, "lower_bound": lb, "upper_bound": ub,
            "base_value": base, "description": description,
        })

    # --- Lower model: Kh multipliers ---
    for k in range(1, 4):
        _add(f"kh_mult_lay{k}", "kh", "lower", "log", 0.1, 10.0, 1.0,
             f"Horizontal K multiplier, layer {k}")

    # --- Lower model: Vka multipliers ---
    for k in range(1, 4):
        _add(f"vka_mult_lay{k}", "vka", "lower", "log", 0.1, 10.0, 1.0,
             f"Vertical K anisotropy multiplier, layer {k}")

    # --- Lower model: HFB fault conductivities ---
    pval = load_pval(Path("models/calibration/2021 extended model/lower/PVAL_Base.txt"))
    for name, base_val in pval.items():
        _add(f"hfb_{name.lower()}", "hfb", "lower", "log", 0.01, 100.0, base_val,
             f"HFB {name} fault conductivity")

    # --- Lower model: GHB ---
    _add("ghb_cond_scale", "ghb", "lower", "log", 0.1, 10.0, 1.0,
         "GHB conductance scale factor")
    _add("ghb_head_offset", "ghb", "lower", "none", -5.0, 5.0, 0.0,
         "GHB head constant offset (ft)")

    # --- Lower model: UZF (zoned by Kh Layer 1 unique values) ---
    kh_zones = get_kh_zones(Path("models/calibration/2021 extended model/lower"))
    for i, kh_val in enumerate(sorted(kh_zones.keys()), 1):
        _add(f"uzf_scale_zone{i}", "uzf_scale", "lower", "none", 0.5, 1.5, 0.75,
             f"UZF scaling factor, Kh zone {i} (Kh={kh_val:.2e})")
        _add(f"uzf_vk_zone{i}", "uzf_vk", "lower", "log", 0.1, 10.0, 1.0,
             f"UZF vertical K multiplier, Kh zone {i} (Kh={kh_val:.2e})")

    # --- Upper model: RCH ---
    _add("rch_scale", "rch", "upper", "log", 0.5, 2.0, 1.0,
         "Recharge array scaling factor")

    # --- Upper model: SFR inflows ---
    sfr_groups = ["beaumont", "southern_tribs", "northern_tribs",
                  "banning_canyon", "potrero", "millard"]
    for grp in sfr_groups:
        _add(f"sfr_inflow_{grp}", "sfr_inflow", "upper", "log", 0.5, 2.0, 1.0,
             f"SFR inflow multiplier: {grp}")

    # --- Upper model: SFR streambed conductance ---
    for grp in sfr_groups:
        _add(f"sfr_cond_{grp}", "sfr_cond", "upper", "log", 0.1, 10.0, 1.0,
             f"SFR streambed conductance multiplier: {grp}")

    return pd.DataFrame(rows)


def get_kh_zones(model_ws: Path) -> dict:
    """
    Derive UZF parameter zones from unique Kh values in Layer 1.
    Returns dict {kh_value: n_cells} for active cells.
    """
    hk = np.loadtxt(Path(model_ws) / "Model_arrays" / "HkLay1.txt")
    ib = np.loadtxt(Path(model_ws) / "Model_arrays" / "IboundLay1.txt")
    hk[ib == 0] = np.nan
    unique_vals = np.unique(hk[~np.isnan(hk)])
    return {float(v): int(np.sum(hk == v)) for v in unique_vals}


def load_pval(pval_path: Path) -> dict:
    """Load PVAL file and return dict of {name: value}."""
    pval = {}
    with open(pval_path) as f:
        f.readline()  # header
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                pval[parts[0]] = float(parts[1])
    return pval


def load_base_arrays(model_ws: Path) -> dict:
    """Load base property arrays from Model_arrays/."""
    arrays = {}
    model_ws = Path(model_ws)
    arr_dir = model_ws / "Model_arrays"

    for prop in ["Hk", "Vk", "Ss", "Sy"]:
        for lay in range(1, 5):
            fname = arr_dir / f"{prop}Lay{lay}.txt"
            if fname.exists():
                arrays[f"{prop}_Lay{lay}"] = np.loadtxt(fname)

    # IBound for masking
    for lay in range(1, 5):
        fname = arr_dir / f"IboundLay{lay}.txt"
        if fname.exists():
            arrays[f"Ibound_Lay{lay}"] = np.loadtxt(fname)

    # UZF vertical K
    uzf_vk = arr_dir / "UZF_vk.txt"
    if uzf_vk.exists():
        arrays["UZF_vk"] = np.loadtxt(uzf_vk)

    return arrays


def parse_hfb_zones(hfb_path: Path) -> dict:
    """Parse HFB file to get cell locations per zone."""
    zones = {}
    current_zone = None
    with open(hfb_path) as f:
        lines = f.readlines()
    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) >= 4 and parts[1] == "HFB":
            current_zone = parts[0]
            zones[current_zone] = []
        elif current_zone and len(parts) >= 5:
            try:
                lay, r1, c1, r2, c2 = [int(x) for x in parts[:5]]
                zones[current_zone].append((lay, r1, c1, r2, c2))
            except ValueError:
                pass
    return zones


def classify_sfr_segments(sfr_path: Path) -> pd.DataFrame:
    """
    Read SFR reach data and classify segments into 6 geographic groups.
    Returns DataFrame with segment, group, mean_row, mean_col.
    """
    with open(sfr_path) as f:
        lines = f.readlines()

    reaches = []
    for i in range(2, 2109):
        parts = lines[i].strip().split()
        if len(parts) >= 5:
            reaches.append({
                "row": int(parts[1]),
                "col": int(parts[2]),
                "segment": int(parts[3]),
            })

    rdf = pd.DataFrame(reaches)
    seg = rdf.groupby("segment").agg(
        mean_row=("row", "mean"), mean_col=("col", "mean")
    ).reset_index()

    # Geographic classification
    def _classify(row):
        r, c = row["mean_row"], row["mean_col"]
        if c < 120:
            return "beaumont"
        elif c >= 170 and c < 195 and r < 90:
            return "potrero"
        elif c >= 195 and r < 100:
            return "millard"
        elif c >= 135 and c < 170 and r < 80:
            return "banning_canyon"
        elif r > 100:
            return "southern_tribs"
        else:
            return "northern_tribs"

    seg["group"] = seg.apply(_classify, axis=1)
    return seg


# ============================================================
# PDF Visualization
# ============================================================

def make_parameter_summary_pdf(
    lower_ws: Path = Path("models/calibration/2021 extended model/lower"),
    upper_ws: Path = Path("models/calibration/2021 extended model/upper"),
    output_pdf: Path = Path("observations/head/parameter_summary.pdf"),
):
    """Generate a multi-page PDF summarizing the PEST parameterization."""
    lower_ws, upper_ws = Path(lower_ws), Path(upper_ws)
    output_pdf = Path(output_pdf)

    params = define_parameters()
    arrays = load_base_arrays(lower_ws)
    hfb_zones = parse_hfb_zones(lower_ws / "HFB_Modified_4_28_2021.hfb")
    pval = load_pval(lower_ws / "PVAL_Base.txt")

    sfr_path = upper_ws / "SFR_extended.sfr"
    sfr_groups = classify_sfr_segments(sfr_path) if sfr_path.exists() else pd.DataFrame()

    ibound1 = arrays.get("Ibound_Lay1", np.ones((193, 305)))

    with PdfPages(str(output_pdf)) as pdf:

        # ---- Page 1: Parameter inventory table ----
        fig, ax = plt.subplots(figsize=(14, 10))
        ax.axis("off")
        ax.set_title("PEST++IES Parameter Inventory", fontsize=16, fontweight="bold", pad=20)

        # Group summary
        grp_summary = params.groupby("group").agg(
            n=("name", "count"),
            model=("model", "first"),
            transform=("transform", "first"),
            lb=("lower_bound", "first"),
            ub=("upper_bound", "first"),
        )
        table_text = f"{'Group':>15s} {'Model':>7s} {'n':>4s} {'Transform':>10s} {'Bounds':>15s}\n"
        table_text += "-" * 55 + "\n"
        for grp, row in grp_summary.iterrows():
            table_text += f"{grp:>15s} {row['model']:>7s} {row['n']:>4d} {row['transform']:>10s} [{row['lb']:.2f}, {row['ub']:.2f}]\n"
        table_text += f"\n{'TOTAL':>15s} {'':>7s} {len(params):>4d}\n"

        ax.text(0.05, 0.92, table_text, transform=ax.transAxes, fontsize=11,
                fontfamily="monospace", verticalalignment="top")

        # Full parameter list
        ax.text(0.55, 0.92, "All Parameters:", transform=ax.transAxes, fontsize=10, fontweight="bold")
        param_list = ""
        for _, p in params.iterrows():
            base_str = f"{p['base_value']:.2e}" if p["transform"] == "log" else f"{p['base_value']:.2f}"
            param_list += f"{p['name']:>25s}  [{p['lower_bound']:>6.2f}, {p['upper_bound']:>6.2f}]  base={base_str}\n"
        ax.text(0.55, 0.88, param_list, transform=ax.transAxes, fontsize=7,
                fontfamily="monospace", verticalalignment="top")

        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Pages 2-3: Kh and Vka spatial maps ----
        for prop, label, units in [("Hk", "Horizontal K", "m/d"), ("Vk", "Vertical K", "m/d")]:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle(f"Lower Model: {label} ({units}) -- Base (Calibrated) Values", fontsize=14, fontweight="bold")

            for k in range(3):
                ax = axes[k]
                key = f"{prop}_Lay{k+1}"
                if key in arrays:
                    arr = arrays[key].copy()
                    ib = arrays.get(f"Ibound_Lay{k+1}", np.ones_like(arr))
                    arr[ib == 0] = np.nan

                    vmin = np.nanpercentile(arr[arr > 0], 5) if np.any(arr > 0) else 1e-6
                    vmax = np.nanpercentile(arr[arr > 0], 95) if np.any(arr > 0) else 1

                    im = ax.imshow(arr, cmap="viridis", norm=LogNorm(vmin=max(vmin, 1e-10), vmax=vmax),
                                   aspect="auto")
                    plt.colorbar(im, ax=ax, shrink=0.7, label=units)
                ax.set_title(f"Layer {k+1}", fontsize=11)
                ax.set_xlabel("Column")
                ax.set_ylabel("Row")

            fig.tight_layout(rect=[0, 0, 1, 0.93])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

        # ---- Page 4: HFB fault map ----
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.set_title("Lower Model: HFB Fault Zones (colored by base conductivity)", fontsize=14, fontweight="bold")

        # Plot ibound background
        ax.imshow(np.where(ibound1 > 0, 0.9, np.nan), cmap="Greys", vmin=0, vmax=1, aspect="auto", alpha=0.3)

        import matplotlib.cm as cm
        cmap = cm.get_cmap("coolwarm")
        all_vals = list(pval.values())
        log_min, log_max = np.log10(min(all_vals)), np.log10(max(all_vals))

        for zone_name, cells in hfb_zones.items():
            val = pval.get(zone_name, 1e-4)
            norm_val = (np.log10(val) - log_min) / (log_max - log_min) if log_max > log_min else 0.5
            color = cmap(norm_val)

            for _, r1, c1, r2, c2, *_ in cells:
                ax.plot([c1 - 1, c2 - 1], [r1 - 1, r2 - 1], "-", color=color, linewidth=1.5, alpha=0.8)

        # Add zone labels at centroids
        for zone_name, cells in hfb_zones.items():
            rows = [r1 for _, r1, _, _, _ in cells]
            cols = [c1 for _, _, c1, _, _ in cells]
            mr, mc = np.mean(rows), np.mean(cols)
            ax.annotate(zone_name, (mc, mr), fontsize=6, fontweight="bold", ha="center",
                       bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))

        ax.set_xlim(0, 305)
        ax.set_ylim(193, 0)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=LogNorm(vmin=min(all_vals), vmax=max(all_vals)))
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label="HFB Conductivity (m/d)", shrink=0.6)

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Page 5: HFB parameter bar chart with bounds ----
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.set_title("HFB Fault Conductivities: Base Values with PEST Bounds", fontsize=14, fontweight="bold")

        hfb_params = params.loc[params.group == "hfb"].copy()
        hfb_params["zone"] = hfb_params["name"].str.replace("hfb_", "").str.upper()
        hfb_params = hfb_params.sort_values("base_value")

        x = range(len(hfb_params))
        ax.bar(x, hfb_params["base_value"], color="steelblue", alpha=0.8, label="Base value")
        # Show bounds as multiplier range
        for i, (_, p) in enumerate(hfb_params.iterrows()):
            lo = p["base_value"] * p["lower_bound"]
            hi = p["base_value"] * p["upper_bound"]
            ax.plot([i, i], [lo, hi], "k-", linewidth=1.5)
            ax.plot([i - 0.15, i + 0.15], [lo, lo], "k-", linewidth=1)
            ax.plot([i - 0.15, i + 0.15], [hi, hi], "k-", linewidth=1)

        ax.set_xticks(list(x))
        ax.set_xticklabels(hfb_params["zone"], rotation=45, ha="right", fontsize=9)
        ax.set_yscale("log")
        ax.set_ylabel("Conductivity (m/d)")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Page 6: GHB boundary head time series with bounds ----
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.set_title("GHB Boundary Head: Base Values with ±5 ft Adjustment Range", fontsize=14, fontweight="bold")

        # Parse GHB heads from file
        ghb_path = lower_ws / "GHB_ExpandedModified_Base.ghb"
        if ghb_path.exists():
            ghb_heads = []
            with open(ghb_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5 and parts[0] not in ("#", "!"):
                        try:
                            head = float(parts[3])
                            if 100 < head < 1000:
                                ghb_heads.append(head)
                        except (ValueError, IndexError):
                            pass

            # Take unique heads per SP (26 cells per SP, all same head)
            ghb_unique = []
            for i in range(0, len(ghb_heads), 26):
                if i < len(ghb_heads):
                    ghb_unique.append(ghb_heads[i])

            dates = pd.date_range("1970-01-01", periods=len(ghb_unique), freq="MS")
            ax.plot(dates, ghb_unique, "b-", linewidth=1, label="Base GHB head")
            ghb_arr = np.array(ghb_unique)
            ax.fill_between(dates, ghb_arr - 5, ghb_arr + 5, alpha=0.2, color="blue", label="±5 ft bound")
            ax.set_ylabel("Head (ft)")
            ax.legend()
            ax.grid(True, alpha=0.3)

        fig.tight_layout()
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Page 7: UZF zone map (from Kh Layer 1) + UZF Vk ----
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle("Lower Model: UZF Parameter Zones (derived from Kh Layer 1)", fontsize=14, fontweight="bold")

        # Left: Kh zone map
        ax = axes[0]
        hk1 = arrays.get("Hk_Lay1")
        if hk1 is not None:
            hk_display = hk1.copy()
            hk_display[ibound1 == 0] = np.nan
            # Create zone ID array
            kh_zones_dict = get_kh_zones(lower_ws)
            sorted_vals = sorted(kh_zones_dict.keys())
            zone_arr = np.full_like(hk1, np.nan)
            for zi, v in enumerate(sorted_vals, 1):
                zone_arr[np.isclose(hk1, v)] = zi
            zone_arr[ibound1 == 0] = np.nan

            im = ax.imshow(zone_arr, cmap="tab10", vmin=0.5, vmax=9.5, aspect="auto")
            cbar = plt.colorbar(im, ax=ax, shrink=0.7, label="Zone ID")
            cbar.set_ticks(range(1, len(sorted_vals) + 1))
            cbar.set_ticklabels([f"Z{i}\n({v:.1e})" for i, v in enumerate(sorted_vals, 1)])
            ax.set_title("Kh Zones (9 zones, 2 UZF params each)", fontsize=10)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")

        # Right: UZF Vk base array
        ax = axes[1]
        if "UZF_vk" in arrays:
            arr = arrays["UZF_vk"].copy()
            arr[arr == 0] = np.nan
            im = ax.imshow(arr, cmap="YlOrBr", aspect="auto")
            plt.colorbar(im, ax=ax, label="UZF Vk (base)", shrink=0.7)
            ax.set_title("UZF Vertical K (base values)", fontsize=10)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Page 8: Prior distribution histograms ----
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle("Prior Parameter Distributions (log-uniform where log-transformed)", fontsize=14, fontweight="bold")
        axes = axes.flatten()

        groups_to_plot = ["kh", "vka", "hfb", "ghb", "sfr_inflow", "sfr_cond"]
        for i, grp in enumerate(groups_to_plot):
            ax = axes[i]
            gp = params.loc[params.group == grp]
            if len(gp) == 0:
                ax.axis("off")
                continue

            lb, ub = gp.iloc[0]["lower_bound"], gp.iloc[0]["upper_bound"]
            transform = gp.iloc[0]["transform"]

            if transform == "log":
                x = np.linspace(np.log10(lb), np.log10(ub), 100)
                ax.fill_between(x, 1.0 / (np.log10(ub) - np.log10(lb)), alpha=0.3, color="steelblue")
                ax.axvline(0, color="red", ls="--", alpha=0.5, label="Base (mult=1)")
                ax.set_xlabel(f"log10(multiplier)")
                ax.set_title(f"{grp} ({len(gp)} params)", fontsize=10)
            else:
                x = np.linspace(lb, ub, 100)
                ax.fill_between(x, 1.0 / (ub - lb), alpha=0.3, color="steelblue")
                ax.axvline(gp.iloc[0]["base_value"], color="red", ls="--", alpha=0.5, label="Base")
                ax.set_xlabel("Value")
                ax.set_title(f"{grp} ({len(gp)} params)", fontsize=10)

            ax.legend(fontsize=7)
            ax.set_ylabel("Prior density")
            ax.grid(True, alpha=0.2)

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        pdf.savefig(fig, dpi=150)
        plt.close(fig)

        # ---- Page 9: SFR segment group map ----
        if len(sfr_groups) > 0:
            fig, ax = plt.subplots(figsize=(14, 7))
            ax.set_title("Upper Model: SFR Segment Groups (6 inflow parameter groups)", fontsize=14, fontweight="bold")

            ax.imshow(np.where(ibound1 > 0, 0.95, np.nan), cmap="Greys", vmin=0, vmax=1, aspect="auto", alpha=0.2)

            colors = {"beaumont": "blue", "southern_tribs": "green", "northern_tribs": "orange",
                      "banning_canyon": "red", "potrero": "purple", "millard": "brown"}

            # Read reaches for plotting
            reaches = []
            with open(sfr_path) as f:
                sfr_lines = f.readlines()
            for i in range(2, 2109):
                parts = sfr_lines[i].strip().split()
                if len(parts) >= 5:
                    reaches.append({"row": int(parts[1]), "col": int(parts[2]), "segment": int(parts[3])})
            reach_df = pd.DataFrame(reaches).merge(sfr_groups[["segment", "group"]], on="segment")

            for grp, color in colors.items():
                sub = reach_df.loc[reach_df.group == grp]
                n_seg = sub.segment.nunique()
                ax.scatter(sub.col - 1, sub.row - 1, c=color, s=3, label=f"{grp} ({n_seg} seg)", alpha=0.7)

            ax.set_xlim(0, 305)
            ax.set_ylim(193, 0)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            ax.legend(fontsize=9, markerscale=3)

            fig.tight_layout()
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    # Export parameter table
    csv_path = output_pdf.with_suffix(".csv")
    params.to_csv(csv_path, index=False, float_format="%.6e")
    print(f"PDF saved: {output_pdf}")
    print(f"CSV saved: {csv_path}")
    print(f"Total parameters: {len(params)}")
    return params


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    make_parameter_summary_pdf()
