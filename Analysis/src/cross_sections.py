"""
Generate geologic-style cross-sections of the 3-layer lower MODFLOW-NWT model.

Produces 6 cross-sections (3 E-W along rows, 3 N-S along columns) showing
layer geometry with layer-number labels, each with an inset location map.
Output: individual PNGs + combined PDF.

Usage:
    conda run -n calam_modeling python Analysis/src/cross_sections.py
"""

from pathlib import Path

import contextily as cx
import flopy
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from shapely.geometry import box, LineString
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1]  # Analysis/
MODEL_WS = BASE / "models" / "calibration" / "2021 calibrated model" / "lower"
OUT_DIR = BASE / "output" / "cross_sections"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# proj4 string avoids broken EPSG database on some conda envs
CRS_PROJ4 = "+proj=utm +zone=11 +datum=NAD83 +units=m +no_defs"
BASIN_SHP = BASE / "gis" / "shp" / "reference" / "San_Gorgonio_Pass_Groundwater_Basin.shp"

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
LAYER_COLORS = {
    1: "#F2CC8F",  # sandy tan
    2: "#81B29A",  # sage green
    3: "#3D405B",  # slate blue-gray
}
DPI = 300


# ===== Data loading =====

def load_model():
    nam_file = next(MODEL_WS.glob("*.nam"))
    return flopy.modflow.Modflow.load(
        nam_file.name, model_ws=str(MODEL_WS), load_only=["dis", "bas6"]
    )


def load_basin_boundary():
    poly = gpd.read_file(BASIN_SHP)
    return poly.to_crs(CRS_PROJ4)


def model_active_boundary(model):
    ibound = model.bas6.ibound.array
    any_active = np.any(ibound != 0, axis=0)
    g = model.modelgrid
    dx, dy = g.delr[0], g.delc[0]
    polys = []
    for i in range(g.nrow):
        for j in range(g.ncol):
            if any_active[i, j]:
                x0 = g.xoffset + j * dx
                y0 = g.yoffset + (g.nrow - i - 1) * dy
                polys.append(box(x0, y0, x0 + dx, y0 + dy))
    outline = unary_union(polys)
    return gpd.GeoDataFrame(geometry=[outline], crs=CRS_PROJ4)


# ===== Section geometry helpers =====

def section_line_geom(model, line_dict):
    g = model.modelgrid
    dx, dy = g.delr[0], g.delc[0]
    if "row" in line_dict:
        row = line_dict["row"]
        y = g.yoffset + (g.nrow - row - 0.5) * dy
        x0 = g.xoffset
        x1 = g.xoffset + g.ncol * dx
        return LineString([(x0, y), (x1, y)])
    else:
        col = line_dict["column"]
        x = g.xoffset + (col + 0.5) * dx
        y0 = g.yoffset
        y1 = g.yoffset + g.nrow * dy
        return LineString([(x, y0), (x, y1)])


def find_all3_active_mask(model):
    ibound = model.bas6.ibound.array
    return np.all(ibound != 0, axis=0)


def select_sections(model):
    mask = find_all3_active_mask(model)
    active_rows = np.where(mask.any(axis=1))[0]
    active_cols = np.where(mask.any(axis=0))[0]

    cols_per_row = mask.sum(axis=1)
    best_row = int(np.argmax(cols_per_row))

    sections = {
        "A": {"row": best_row},
        "B": {"row": int(active_rows[max(0, len(active_rows) // 6)])},
        "C": {"row": int(active_rows[min(len(active_rows) - 1,
                                          5 * len(active_rows) // 6)])},
        "D": {"column": int(active_cols[len(active_cols) // 6])},
        "E": {"column": int(active_cols[len(active_cols) // 2])},
        "F": {"column": int(active_cols[5 * len(active_cols) // 6])},
    }

    for name, spec in sections.items():
        key = "row" if "row" in spec else "column"
        direction = "E-W along row" if key == "row" else "N-S along column"
        print("  Section {}: {} {}".format(name, direction, spec[key]))

    return sections


def build_layer_array(model):
    nlay, nrow, ncol = model.dis.nlay, model.dis.nrow, model.dis.ncol
    layer_arr = np.zeros((nlay, nrow, ncol), dtype=float)
    for k in range(nlay):
        layer_arr[k, :, :] = k + 1
    return layer_arr


# ===== Inset map =====

def add_inset_map(fig, ax_main, model, line_dict, section_name,
                  basin_gdf, model_boundary_gdf):
    ax_ins = inset_axes(ax_main, width="25%", height="90%", loc="upper left",
                        borderpad=1)

    basin_gdf.boundary.plot(ax=ax_ins, color="#2176AE", linewidth=1.5)
    model_boundary_gdf.boundary.plot(ax=ax_ins, color="k", linewidth=1.2,
                                     linestyle="--")

    line_geom = section_line_geom(model, line_dict)
    gpd.GeoDataFrame(geometry=[line_geom], crs=CRS_PROJ4).plot(
        ax=ax_ins, color="red", linewidth=2.5)

    total = gpd.GeoDataFrame(
        geometry=list(basin_gdf.geometry) + list(model_boundary_gdf.geometry),
        crs=CRS_PROJ4,
    )
    minx, miny, maxx, maxy = total.total_bounds
    pad = 3000
    ax_ins.set_xlim(minx - pad, maxx + pad)
    ax_ins.set_ylim(miny - pad, maxy + pad)

    try:
        cx.add_basemap(ax_ins, crs=CRS_PROJ4,
                       source=cx.providers.Esri.WorldTopoMap,
                       zoom=11, alpha=0.5)
    except Exception:
        try:
            cx.add_basemap(ax_ins, crs=CRS_PROJ4,
                           source=cx.providers.OpenStreetMap.Mapnik,
                           zoom=11, alpha=0.5)
        except Exception:
            pass

    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    ax_ins.set_aspect("equal")

    handles = [
        Line2D([0], [0], color="#2176AE", lw=1.5, label="Basin"),
        Line2D([0], [0], color="k", lw=1.2, ls="--", label="Model"),
        Line2D([0], [0], color="red", lw=2.5,
               label="Section " + section_name),
    ]
    ax_ins.legend(handles=handles, fontsize=6, loc="lower left",
                  framealpha=0.85, handlelength=1.5)

    return ax_ins


# ===== Main plot =====

def plot_section(model, line_dict, section_name, orientation,
                 basin_gdf, model_boundary_gdf):
    fig, ax = plt.subplots(figsize=(16, 5))

    xs = flopy.plot.PlotCrossSection(model=model, line=line_dict, ax=ax)

    layer_arr = build_layer_array(model)
    cmap = ListedColormap([LAYER_COLORS[1], LAYER_COLORS[2], LAYER_COLORS[3]])
    bounds = [0.5, 1.5, 2.5, 3.5]
    norm = BoundaryNorm(bounds, cmap.N)

    xs.plot_array(layer_arr, cmap=cmap, norm=norm, ax=ax)
    xs.plot_grid(ax=ax, colors="k", linewidths=0.3, alpha=0.4)

    # Cover inactive cells with white on top of everything so they disappear
    inactive_patches = xs.plot_inactive(color_noflow="white")
    if inactive_patches is not None:
        inactive_patches.set_edgecolor("white")
        inactive_patches.set_zorder(10)

    if "row" in line_dict:
        direction_label = "E-W along Row " + str(line_dict["row"])
        ax.set_xlabel("Distance East (m)")
    else:
        direction_label = "N-S along Column " + str(line_dict["column"])
        ax.set_xlabel("Distance North (m)")

    ax.set_ylabel("Elevation (m)")
    ax.set_title("Section " + section_name + " \u2014 " + direction_label,
                 fontsize=13)

    ax.yaxis.grid(True, alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    legend_patches = [
        mpatches.Patch(facecolor=LAYER_COLORS[1], edgecolor="k", linewidth=0.5,
                       label="Layer 1"),
        mpatches.Patch(facecolor=LAYER_COLORS[2], edgecolor="k", linewidth=0.5,
                       label="Layer 2"),
        mpatches.Patch(facecolor=LAYER_COLORS[3], edgecolor="k", linewidth=0.5,
                       label="Layer 3"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=9,
              framealpha=0.9)

    add_inset_map(fig, ax, model, line_dict, section_name,
                  basin_gdf, model_boundary_gdf)

    fig.subplots_adjust(left=0.06, right=0.95, top=0.92, bottom=0.14)
    return fig


# ===== Entry point =====

def main():
    print("Loading lower model...")
    model = load_model()
    print("  Grid: {} layers, {} rows, {} cols".format(
        model.dis.nlay, model.dis.nrow, model.dis.ncol))

    print("Loading basin boundary...")
    basin_gdf = load_basin_boundary()

    print("Building model active boundary...")
    model_boundary_gdf = model_active_boundary(model)

    print("Selecting cross-section locations...")
    sections = select_sections(model)

    figs = {}
    for name, spec in sections.items():
        orientation = "EW" if "row" in spec else "NS"
        print("Plotting Section " + name + "...")
        fig = plot_section(model, spec, name, orientation,
                           basin_gdf, model_boundary_gdf)

        png_path = OUT_DIR / ("section_" + name + ".png")
        fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
        print("  Saved " + png_path.name)
        figs[name] = fig

    pdf_path = OUT_DIR / "lower_model_cross_sections.pdf"
    with PdfPages(str(pdf_path)) as pdf:
        for name in sorted(figs):
            pdf.savefig(figs[name], bbox_inches="tight")
    print("\nCombined PDF: " + str(pdf_path))

    plt.close("all")
    print("Done.")


if __name__ == "__main__":
    main()
