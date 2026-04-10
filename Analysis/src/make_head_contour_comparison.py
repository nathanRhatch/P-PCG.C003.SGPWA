"""
make_head_contour_comparison.py - Simulated head contours & difference maps
===========================================================================
Compares calibrated vs extended model heads at multiple stress periods.

Pages per time slice:
  - Side-by-side colorfloods (calibrated left, extended right)
  - Head difference map (extended - calibrated)

All pages use consistent colorbar limits for direct visual comparison.

Usage:
    python src/make_head_contour_comparison.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
import flopy


def _sp_to_date(sp, start="1970-01-01"):
    """Convert 0-based stress period index to date string."""
    dt = pd.Timestamp(start) + pd.DateOffset(months=int(sp))
    return dt.strftime("%b %Y")


def _load_heads(hds_path, sp, layer=0):
    """Load head array for a given stress period and layer."""
    hf = flopy.utils.HeadFile(str(hds_path))
    data = hf.get_data(kstpkper=(0, sp))
    hf.close()
    heads = data[layer, :, :]
    return heads


def _mask_inactive(heads, ibound, threshold=-9000):
    """Mask dry/inactive cells."""
    masked = np.ma.array(heads, dtype=float)
    masked[heads < threshold] = np.ma.masked
    masked[ibound <= 0] = np.ma.masked
    return masked


def make_head_contour_pdf(
    cal_hds=Path("models/calibration/2021 calibrated model/lower/Lower.hds"),
    ext_hds=Path("models/calibration/2021 extended model/lower/Lower.hds"),
    ibound_path=Path("models/calibration/2021 extended model/lower/Model_arrays/IboundLay1.txt"),
    output_pdf=Path("observations/head/head_contours_comparison.pdf"),
    layer=0,
    model_start="1970-01-01",
):
    cal_hds, ext_hds = Path(cal_hds), Path(ext_hds)
    ibound = np.loadtxt(ibound_path) if Path(ibound_path).exists() else np.ones((193, 305))
    M_TO_FT = 1.0 / 0.3048

    # Stress periods to compare:
    # Calibrated model has SP 0-599 (Jan 1970 - Dec 2019)
    # Extended model has SP 0-668 (Jan 1970 - Sep 2025)
    # Pick ~every 5 years through calibration period, then annual through extension
    comparison_sps = [
        0,      # Jan 1970
        59,     # Dec 1974
        119,    # Dec 1979
        179,    # Dec 1984
        239,    # Dec 1989
        299,    # Dec 1994
        359,    # Dec 1999
        419,    # Dec 2004
        479,    # Dec 2009
        539,    # Dec 2014
        575,    # Apr 2018
        599,    # Dec 2019 (last calibrated SP)
    ]
    # Extension-only SPs (only extended model)
    extension_sps = [
        611,    # Dec 2020
        623,    # Dec 2021
        635,    # Dec 2022
        647,    # Dec 2023
        659,    # Dec 2024
        668,    # Sep 2025 (last SP)
    ]

    # ---- Pre-compute global color limits from a few representative SPs ----
    print("Computing consistent colorbar limits...")
    sample_sps = [0, 119, 299, 479, 599]
    all_heads = []
    for sp in sample_sps:
        h = _load_heads(cal_hds, sp, layer) * M_TO_FT
        hm = _mask_inactive(h, ibound)
        all_heads.append(hm.compressed())
        h = _load_heads(ext_hds, sp, layer) * M_TO_FT
        hm = _mask_inactive(h, ibound)
        all_heads.append(hm.compressed())
    all_vals = np.concatenate(all_heads)
    vmin_head = np.percentile(all_vals, 1)
    vmax_head = np.percentile(all_vals, 99)
    print(f"  Head range (Layer {layer+1}): {vmin_head:.0f} - {vmax_head:.0f} ft")

    # Difference limits from end of calibration
    cal_end = _mask_inactive(_load_heads(cal_hds, 599, layer) * M_TO_FT, ibound)
    ext_end = _mask_inactive(_load_heads(ext_hds, 599, layer) * M_TO_FT, ibound)
    diff_end = ext_end - cal_end
    vmax_diff = max(abs(np.nanpercentile(diff_end.compressed(), 2)),
                    abs(np.nanpercentile(diff_end.compressed(), 98)))
    vmax_diff = max(vmax_diff, 10)  # minimum range
    print(f"  Diff range: +/-{vmax_diff:.0f} ft")

    # Contour levels
    contour_levels = np.arange(
        np.floor(vmin_head / 100) * 100,
        np.ceil(vmax_head / 100) * 100 + 50,
        50,
    )

    print(f"Generating PDF with {len(comparison_sps)} comparison + {len(extension_sps)} extension time slices...")

    with PdfPages(str(output_pdf)) as pdf:

        # ============================================================
        # Side-by-side comparison pages (both models)
        # ============================================================
        for sp in comparison_sps:
            date_str = _sp_to_date(sp, model_start)
            print(f"  SP {sp}: {date_str}")

            cal_h = _mask_inactive(_load_heads(cal_hds, sp, layer) * M_TO_FT, ibound)
            ext_h = _mask_inactive(_load_heads(ext_hds, sp, layer) * M_TO_FT, ibound)
            diff_h = ext_h - cal_h

            # Page A: Side-by-side colorfloods
            fig, axes = plt.subplots(1, 3, figsize=(20, 7))
            fig.suptitle(
                f"Simulated Head (ft, Layer {layer+1}) -- {date_str}  (SP {sp})",
                fontsize=14, fontweight="bold",
            )

            for i, (arr, title) in enumerate([
                (cal_h, "Calibrated (2021)"),
                (ext_h, "Extended"),
            ]):
                ax = axes[i]
                im = ax.pcolormesh(
                    arr, cmap="viridis", vmin=vmin_head, vmax=vmax_head,
                    rasterized=True,
                )
                # Contour lines
                try:
                    cs = ax.contour(
                        arr, levels=contour_levels, colors="black",
                        linewidths=0.4, alpha=0.5,
                    )
                    ax.clabel(cs, inline=True, fontsize=5, fmt="%.0f")
                except Exception:
                    pass
                ax.set_ylim(193, 0)
                ax.set_xlim(0, 305)
                ax.set_aspect("equal")
                ax.set_title(title, fontsize=11)
                ax.set_xlabel("Column")
                ax.set_ylabel("Row")
                plt.colorbar(im, ax=ax, label="Head (ft)", shrink=0.7)

            # Difference panel
            ax = axes[2]
            norm_diff = TwoSlopeNorm(vmin=-vmax_diff, vcenter=0, vmax=vmax_diff)
            im = ax.pcolormesh(
                diff_h, cmap="RdBu", norm=norm_diff, rasterized=True,
            )
            ax.set_ylim(193, 0)
            ax.set_xlim(0, 305)
            ax.set_aspect("equal")
            ax.set_title("Difference (Ext - Cal)", fontsize=11)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            plt.colorbar(im, ax=ax, label="Head diff (ft)", shrink=0.7)

            # Stats annotation
            valid_diff = diff_h.compressed()
            if len(valid_diff) > 0:
                fig.text(
                    0.5, 0.01,
                    f"Diff stats: mean={np.mean(valid_diff):+.1f} ft, "
                    f"median={np.median(valid_diff):+.1f} ft, "
                    f"min={np.min(valid_diff):+.1f}, max={np.max(valid_diff):+.1f}, "
                    f"std={np.std(valid_diff):.1f}",
                    ha="center", fontsize=9, fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
                )

            fig.tight_layout(rect=[0, 0.03, 1, 0.94])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

        # ============================================================
        # Extension-only pages (extended model only + diff from Dec 2019)
        # ============================================================
        # Reference: extended model at Dec 2019 (SP 599)
        ext_ref = _mask_inactive(_load_heads(ext_hds, 599, layer) * M_TO_FT, ibound)

        for sp in extension_sps:
            date_str = _sp_to_date(sp, model_start)
            print(f"  SP {sp}: {date_str} (extension only)")

            ext_h = _mask_inactive(_load_heads(ext_hds, sp, layer) * M_TO_FT, ibound)
            diff_from_2019 = ext_h - ext_ref

            fig, axes = plt.subplots(1, 2, figsize=(16, 7))
            fig.suptitle(
                f"Extended Model Head (ft, Layer {layer+1}) -- {date_str}  (SP {sp})",
                fontsize=14, fontweight="bold",
            )

            # Colorflood
            ax = axes[0]
            im = ax.pcolormesh(
                ext_h, cmap="viridis", vmin=vmin_head, vmax=vmax_head,
                rasterized=True,
            )
            try:
                cs = ax.contour(
                    ext_h, levels=contour_levels, colors="black",
                    linewidths=0.4, alpha=0.5,
                )
                ax.clabel(cs, inline=True, fontsize=5, fmt="%.0f")
            except Exception:
                pass
            ax.set_ylim(193, 0)
            ax.set_xlim(0, 305)
            ax.set_aspect("equal")
            ax.set_title("Simulated Head", fontsize=11)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            plt.colorbar(im, ax=ax, label="Head (ft)", shrink=0.7)

            # Difference from Dec 2019
            ax = axes[1]
            norm_ext = TwoSlopeNorm(vmin=-vmax_diff, vcenter=0, vmax=vmax_diff)
            im = ax.pcolormesh(
                diff_from_2019, cmap="RdBu", norm=norm_ext, rasterized=True,
            )
            ax.set_ylim(193, 0)
            ax.set_xlim(0, 305)
            ax.set_aspect("equal")
            ax.set_title("Change from Dec 2019 (SP 599)", fontsize=11)
            ax.set_xlabel("Column")
            ax.set_ylabel("Row")
            plt.colorbar(im, ax=ax, label="Head change (ft)", shrink=0.7)

            valid_diff = diff_from_2019.compressed()
            if len(valid_diff) > 0:
                fig.text(
                    0.5, 0.01,
                    f"Change from Dec 2019: mean={np.mean(valid_diff):+.1f} ft, "
                    f"median={np.median(valid_diff):+.1f} ft, "
                    f"min={np.min(valid_diff):+.1f}, max={np.max(valid_diff):+.1f}",
                    ha="center", fontsize=9, fontfamily="monospace",
                    bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
                )

            fig.tight_layout(rect=[0, 0.03, 1, 0.94])
            pdf.savefig(fig, dpi=150)
            plt.close(fig)

    print(f"\nPDF saved: {output_pdf}")
    print(f"  {len(comparison_sps)} comparison pages + {len(extension_sps)} extension pages")
    return output_pdf


if __name__ == "__main__":
    import os, shutil
    os.chdir(Path(__file__).parent.parent)

    out = make_head_contour_pdf()

    # Copy to compiled results
    dest_dir = Path("models/calibration/compiled results/extended model")
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, dest_dir / out.name)
    print(f"Copied to: {dest_dir / out.name}")
