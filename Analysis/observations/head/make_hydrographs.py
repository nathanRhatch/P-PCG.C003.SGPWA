"""
Generate multi-page PDF of USGS well hydrographs with inset location maps,
plus gradient (head difference / distance) time series for selected well pairs.
Each hydrograph page shows all collocated wells (same section+letter, different number).
Pages sorted west to east by longitude.  Gradient pages follow.
"""

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import os

# --- Paths ---
BASE = os.path.dirname(os.path.abspath(__file__))
OBS_CSV = os.path.join(BASE, "usgs_observed_head_raw.csv")
WELLS_SHP = os.path.join(BASE, "shp", "usgs_monitoring_wells.shp")
BASIN_SHP = os.path.join(BASE, "..", "..", "gis", "shp", "reference", "i08_B118_v6_2.shp")
OUTPUT_PDF = os.path.join(BASE, "usgs_hydrographs_v3.pdf")

# --- Define well groups ---
# Format: {group_label: (township_range_prefix, section_letter_pattern)}
WELL_GROUPS = {
    "10N": ("003S002E", "10N"),
    "15P": ("003S002E", "15P"),
    "07D": ("003S003E", "07D"),
    "07M": ("003S003E", "07M"),
    "08L": ("003S003E", "08L"),
    "08M": ("003S003E", "08M"),
    "09M": ("003S003E", "09M"),
    "10P": ("003S003E", "10P"),
    "20D": ("003S004E", "20D"),
    "20F": ("003S004E", "20F"),
    "29F": ("003S004E", "29F"),
}

# --- Gradient pairs (west, east) ---
# Convention: gradient = (head_west - head_east) / distance
#   positive => flow is eastward,  negative => flow is westward
GRADIENT_PAIRS = [
    ("10P", "20D"),
    ("08L", "09M"),
    ("07D", "08M"),
    ("07M", "08M"),
    ("15P", "07M"),
]

FT_TO_M = 0.3048
DEG_TO_FT = 364_000  # approximate feet per degree of latitude

# --- Load data ---
print("Loading observations...")
obs = pd.read_csv(OBS_CSV, parse_dates=["datetime"])

# Filter out bad values (sentinel -999999, negatives, etc.)
n_before = len(obs)
obs = obs[obs["head_ft"] > 0].copy()
print(f"  Filtered bad values: {n_before} -> {len(obs)} rows ({n_before - len(obs)} removed)")

print("Loading well locations...")
wells_gdf = gpd.read_file(WELLS_SHP)

print("Loading basin boundaries...")
basins_raw = gpd.read_file(BASIN_SHP)
# Filter to Coachella Valley / San Gorgonio Pass subbasins
basins = basins_raw[
    basins_raw["Basin_Name"].str.contains("COACHELLA", case=False, na=False)
].to_crs(epsg=4326)

# --- Build well group data ---
groups = []  # list of dicts
group_dict = {}  # label -> group dict (for gradient lookup)

for label, (twp_rng, sec_let) in WELL_GROUPS.items():
    pattern = f"{twp_rng}{sec_let}"
    matching_names = sorted(
        obs["targetname"][obs["targetname"].str.startswith(pattern)].unique()
    )
    if len(matching_names) == 0:
        print(f"  WARNING: No observation data for group {label} ({pattern}*)")
        continue

    group_obs = obs[obs["targetname"].isin(matching_names)].copy()
    group_obs = group_obs.sort_values("datetime")

    well_loc = wells_gdf[wells_gdf["targetname"].str.startswith(pattern)]
    if len(well_loc) == 0:
        print(f"  WARNING: No shapefile location for group {label}")
        continue

    rep_geom = well_loc.iloc[0].geometry
    lon, lat = rep_geom.x, rep_geom.y

    # Compute daily mean head for the group (average across collocated wells)
    daily_mean = (
        group_obs.set_index("datetime")
        .resample("D")["head_ft"]
        .mean()
        .dropna()
        .reset_index()
    )
    daily_mean.columns = ["datetime", "head_ft_mean"]

    g = {
        "label": label,
        "twp_rng": twp_rng,
        "wells": matching_names,
        "obs": group_obs,
        "daily_mean": daily_mean,
        "lon": lon,
        "lat": lat,
    }
    groups.append(g)
    group_dict[label] = g
    short_names = [n.replace(twp_rng, "") for n in matching_names]
    print(f"  Group {label}: {short_names}  ({len(group_obs)} obs, lon={lon:.4f})")

# Sort west to east (most negative longitude first)
groups.sort(key=lambda g: g["lon"])
print(f"\nPage order (west to east): {[g['label'] for g in groups]}")

# --- Compute fixed map extent (same for all insets) ---
all_lons = [g["lon"] for g in groups]
all_lats = [g["lat"] for g in groups]
lon_buf = max(0.05, (max(all_lons) - min(all_lons)) * 0.3)
lat_buf = max(0.03, (max(all_lats) - min(all_lats)) * 0.3)
map_extent = [
    min(all_lons) - lon_buf,
    max(all_lons) + lon_buf,
    min(all_lats) - lat_buf,
    max(all_lats) + lat_buf,
]
print(f"Map extent: lon=[{map_extent[0]:.3f}, {map_extent[1]:.3f}], "
      f"lat=[{map_extent[2]:.3f}, {map_extent[3]:.3f}]")

# --- Compute consistent y-axis limits across all groups ---
all_head_ft = pd.concat([g["obs"]["head_ft"] for g in groups])
y_min = np.floor(all_head_ft.min() / 50) * 50
y_max = np.ceil(all_head_ft.max() / 50) * 50
print(f"Consistent y-axis: {y_min:.0f} to {y_max:.0f} ft "
      f"({y_min * FT_TO_M:.1f} to {y_max * FT_TO_M:.1f} m)")

# --- Compute consistent x-axis limits across all groups ---
all_dates = pd.concat([g["obs"]["datetime"] for g in groups])
x_min = all_dates.min() - pd.Timedelta(days=180)
x_max = all_dates.max() + pd.Timedelta(days=180)
print(f"Consistent x-axis: {x_min.strftime('%Y-%m')} to {x_max.strftime('%Y-%m')}")

# --- Precompute gradient data for each pair ---
def haversine_ft(lon1, lat1, lon2, lat2):
    """Approximate distance in feet between two lon/lat points."""
    mean_lat = np.radians((lat1 + lat2) / 2)
    dlat = (lat2 - lat1) * DEG_TO_FT
    dlon = (lon2 - lon1) * np.cos(mean_lat) * DEG_TO_FT
    return np.sqrt(dlat**2 + dlon**2)

gradient_data = []
for west_label, east_label in GRADIENT_PAIRS:
    # (sorting happens after all pairs are built)
    gw = group_dict.get(west_label)
    ge = group_dict.get(east_label)
    if gw is None or ge is None:
        print(f"  WARNING: Gradient pair {west_label}-{east_label} skipped (missing data)")
        continue

    # Ensure west is actually west
    if gw["lon"] > ge["lon"]:
        gw, ge = ge, gw
        west_label, east_label = east_label, west_label

    dist_ft = haversine_ft(gw["lon"], gw["lat"], ge["lon"], ge["lat"])

    # Merge using nearest-date matching (within 30-day tolerance)
    west_sorted = gw["daily_mean"].sort_values("datetime").reset_index(drop=True)
    east_sorted = ge["daily_mean"].sort_values("datetime").reset_index(drop=True)
    merged = pd.merge_asof(
        west_sorted, east_sorted,
        on="datetime",
        tolerance=pd.Timedelta(days=30),
        direction="nearest",
        suffixes=("_west", "_east"),
    ).dropna()
    merged["gradient"] = (merged["head_ft_mean_west"] - merged["head_ft_mean_east"]) / dist_ft
    merged = merged.sort_values("datetime")

    gradient_data.append({
        "west": west_label,
        "east": east_label,
        "dist_ft": dist_ft,
        "data": merged,
    })
    print(f"  Gradient {west_label} -> {east_label}: {len(merged)} common dates, "
          f"dist={dist_ft:.0f} ft ({dist_ft/5280:.2f} mi)")

# Sort gradient pairs by the western well's longitude (west-most first)
gradient_data.sort(key=lambda gd: group_dict[gd["west"]]["lon"])
print(f"  Gradient page order: {[(g['west']+'->'+g['east']) for g in gradient_data]}")

# --- Color palette for individual wells ---
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
GRAD_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

# =====================================================================
# Generate PDF
# =====================================================================
print(f"\nGenerating PDF: {OUTPUT_PDF}")
page_num = 0

with PdfPages(OUTPUT_PDF) as pdf:

    # ----- Hydrograph pages -----
    for gi, grp in enumerate(groups):
        fig = plt.figure(figsize=(11, 7.5))

        # Main axes — leave right margin for inset map
        ax_main = fig.add_axes([0.07, 0.10, 0.58, 0.82])

        for wi, wname in enumerate(grp["wells"]):
            wdata = grp["obs"][grp["obs"]["targetname"] == wname].sort_values("datetime")
            short = wname.replace(grp["twp_rng"], "").rstrip("S")
            color = COLORS[wi % len(COLORS)]
            ax_main.plot(
                wdata["datetime"],
                wdata["head_ft"],
                marker="o",
                markersize=2,
                linewidth=0.8,
                color=color,
                label=short,
                alpha=0.85,
            )

        ax_main.set_xlabel("Date", fontsize=11)
        ax_main.set_ylabel("Water Level (feet amsl)", fontsize=11)
        title_wells = ", ".join(
            w.replace(grp["twp_rng"], "").rstrip("S") for w in grp["wells"]
        )
        ax_main.set_title(
            f"Hydrograph — {grp['twp_rng']} [{title_wells}]",
            fontsize=13, fontweight="bold",
        )
        ax_main.legend(loc="best", fontsize=9, framealpha=0.9)
        ax_main.grid(True, alpha=0.3)
        ax_main.tick_params(axis="both", labelsize=9)

        # Consistent axis limits
        ax_main.set_xlim(x_min, x_max)
        ax_main.set_ylim(y_min, y_max)

        # Secondary y-axis in meters
        ax_m = ax_main.twinx()
        ax_m.set_ylim(y_min * FT_TO_M, y_max * FT_TO_M)
        ax_m.set_ylabel("Water Level (meters amsl)", fontsize=11)
        ax_m.tick_params(axis="y", labelsize=9)

        # --- Inset map — positioned outside the plot, in the right margin ---
        ax_inset = fig.add_axes([0.72, 0.12, 0.26, 0.38])
        basins.plot(
            ax=ax_inset, facecolor="lightyellow",
            edgecolor="gray", linewidth=0.7, alpha=0.7,
        )
        for g2 in groups:
            ax_inset.plot(
                g2["lon"], g2["lat"], "o",
                color="gray", markersize=4, alpha=0.5, zorder=3,
            )
        ax_inset.plot(
            grp["lon"], grp["lat"], "o",
            color="red", markersize=8,
            markeredgecolor="black", markeredgewidth=0.8, zorder=5,
        )
        ax_inset.annotate(
            grp["label"], (grp["lon"], grp["lat"]),
            textcoords="offset points", xytext=(6, 6),
            fontsize=7, fontweight="bold", color="red", zorder=6,
        )
        ax_inset.set_xlim(map_extent[0], map_extent[1])
        ax_inset.set_ylim(map_extent[2], map_extent[3])
        ax_inset.set_xticks([])
        ax_inset.set_yticks([])
        ax_inset.set_title("DWR B118 Basins", fontsize=8, pad=3)
        for spine in ax_inset.spines.values():
            spine.set_linewidth(0.8)

        pdf.savefig(fig, dpi=150)
        plt.close(fig)
        page_num += 1
        print(f"  Page {page_num}: Hydrograph — {grp['label']}")

    # ----- Gradient pages -----
    for gdi, gd in enumerate(gradient_data):
        fig = plt.figure(figsize=(11, 7.5))

        # Main axes — leave right margin for inset map
        ax_main = fig.add_axes([0.07, 0.10, 0.58, 0.82])

        d = gd["data"]
        ax_main.plot(
            d["datetime"], d["gradient"],
            marker="o", markersize=3, linewidth=1.0,
            color=GRAD_COLORS[gdi % len(GRAD_COLORS)], alpha=0.85,
        )
        ax_main.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.5)

        ax_main.set_xlabel("Date", fontsize=11)
        ax_main.set_ylabel("Gradient (ft/ft)", fontsize=11)
        ax_main.set_title(
            f"Hydraulic Gradient — {gd['west']} \u2192 {gd['east']}  "
            f"(dist = {gd['dist_ft']:.0f} ft / {gd['dist_ft']/5280:.2f} mi)",
            fontsize=13, fontweight="bold",
        )
        ax_main.grid(True, alpha=0.3)
        ax_main.tick_params(axis="both", labelsize=9)

        # Consistent x-axis
        ax_main.set_xlim(x_min, x_max)

        # Annotation for sign convention
        ax_main.annotate(
            "(+) = eastward flow          (\u2212) = westward flow",
            xy=(0.5, 0.01), xycoords="axes fraction",
            ha="center", fontsize=9, fontstyle="italic", color="gray",
        )

        # Secondary y-axis in m/m (same numeric value as ft/ft)
        ax_m = ax_main.twinx()
        ax_m.set_ylim(ax_main.get_ylim())
        ax_m.set_ylabel("Gradient (m/m)", fontsize=11)
        ax_m.tick_params(axis="y", labelsize=9)

        # --- Inset map — positioned outside the plot, in the right margin ---
        ax_inset = fig.add_axes([0.72, 0.12, 0.26, 0.38])
        basins.plot(
            ax=ax_inset, facecolor="lightyellow",
            edgecolor="gray", linewidth=0.7, alpha=0.7,
        )
        # All wells as gray dots
        for g2 in groups:
            ax_inset.plot(
                g2["lon"], g2["lat"], "o",
                color="gray", markersize=4, alpha=0.5, zorder=3,
            )
        # Highlight the pair
        gw = group_dict[gd["west"]]
        ge = group_dict[gd["east"]]
        ax_inset.plot(
            gw["lon"], gw["lat"], "o", color="blue", markersize=8,
            markeredgecolor="black", markeredgewidth=0.8, zorder=5,
        )
        ax_inset.plot(
            ge["lon"], ge["lat"], "o", color="red", markersize=8,
            markeredgecolor="black", markeredgewidth=0.8, zorder=5,
        )
        # Arrow from west to east
        ax_inset.annotate(
            "", xy=(ge["lon"], ge["lat"]),
            xytext=(gw["lon"], gw["lat"]),
            arrowprops=dict(
                arrowstyle="->", color="black", lw=1.5,
                connectionstyle="arc3,rad=0",
            ),
            zorder=4,
        )
        ax_inset.annotate(
            gd["west"], (gw["lon"], gw["lat"]),
            textcoords="offset points", xytext=(-8, 8),
            fontsize=7, fontweight="bold", color="blue", zorder=6,
        )
        ax_inset.annotate(
            gd["east"], (ge["lon"], ge["lat"]),
            textcoords="offset points", xytext=(6, -10),
            fontsize=7, fontweight="bold", color="red", zorder=6,
        )
        ax_inset.set_xlim(map_extent[0], map_extent[1])
        ax_inset.set_ylim(map_extent[2], map_extent[3])
        ax_inset.set_xticks([])
        ax_inset.set_yticks([])
        ax_inset.set_title("DWR B118 Basins", fontsize=8, pad=3)
        for spine in ax_inset.spines.values():
            spine.set_linewidth(0.8)

        pdf.savefig(fig, dpi=150)
        plt.close(fig)
        page_num += 1
        print(f"  Page {page_num}: Gradient — {gd['west']} -> {gd['east']}")

print(f"\nDone! {page_num} pages saved to: {OUTPUT_PDF}")
