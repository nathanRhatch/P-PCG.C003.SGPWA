
import flopy
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path 
import re
import matplotlib.pyplot as plt
from src.spatial_utils import SpatialBuilder
from shapely.geometry import Point

crs = "epsg:26911"
M_TO_FT = 3.28084

def m_to_ft(m):
    return m * M_TO_FT

def ft_to_m(ft):
    return ft / M_TO_FT



def load_model_structure(model_workspace):
    model_workspace = Path(model_workspace)
    nam_file = next(model_workspace.glob('*.nam'))
    
    model = flopy.modflow.Modflow.load(nam_file.name,
                                       model_ws=model_workspace,
                                       load_only=['dis','bas6'])
    
    return model


class WellData:
    def __init__(self, data):
        self.data = data

    @property
    def _df(self):
        # Flatten the dict to a list of dicts, adding stress_period as a column
        records = []
        for sp, rows in self.data.items():
            for row in rows:
                rec = row.copy()
                rec['stress_period'] = sp
                records.append(rec)
        return pd.DataFrame(records).set_index('date')

    def to_csv(self, path, **kwargs):
        """Write the DataFrame to a CSV file."""
        self._df.to_csv(path, **kwargs)


class MnwData:
    def __init__(self, data):
        self.data = data

    @property
    def _df(self):
        records = []
        for sp, rows in self.data.items():
            for row in rows:
                rec = row.copy()
                rec['stress_period'] = sp
                records.append(rec)
        return pd.DataFrame(records).set_index('date')

    def to_csv(self, path, **kwargs):
        """Write the DataFrame to a CSV file."""
        self._df.to_csv(path, **kwargs)


class PumpingBuilder:
    def __init__(self,model_workspace,crs):
        self.model_workspace = model_workspace
        self.crs = crs
        self.model = load_model_structure(self.model_workspace)
        self.well_data = WellData(self._load_wel())
        self.mnw_data = MnwData(self._load_mnw())

    def _load_mnw(self) -> dict:
        mnw_path = next(self.model_workspace.glob("*.mnw"))
        data = {}
        with open(mnw_path, 'r') as f:
            # Skip first 4 header lines
            for _ in range(4):
                f.readline()
            while True:
                header = f.readline()
                if not header:
                    break
                header = header.strip()
                if not header:
                    continue
                m = re.match(r'(\d+)\s+(Sp\d+)', header)
                if not m:
                    continue
                nrows, sp = int(m.group(1)), int(m.group(2).split('Sp')[1])-1
                rows = []
                for _ in range(nrows):
                    row = f.readline()
                    if not row:
                        break
                    parts = row.strip().split()
                    if len(parts) < 12:
                        continue
                    layer = int(parts[0])
                    row_num = int(parts[1])
                    col_num = int(parts[2])
                    qdes = float(parts[3])
                    mnflag = parts[4]
                    rw = float(parts[5])
                    skin = float(parts[6])
                    date_val = parts[7]
                    time_val = parts[8]
                    flag1 = parts[9]
                    str_date = parts[10]
                    # flag2 may have spaces, so join the rest
                    flag2 = ' '.join(parts[11:]) if len(parts) > 11 else ''
                    # Convert str_date (yyyy_mm) to pandas datetime
                    try:
                        date = pd.to_datetime(str_date, format='%Y_%m')
                    except Exception:
                        date = pd.NaT
                    # Optionally, parse date_val and time_val for validation, but do not add to rows
                    rows.append({
                        'layer': layer,
                        'row': row_num,
                        'column': col_num,
                        'qdes': qdes,
                        'mnflag': mnflag,
                        'rw': rw,
                        'skin': skin,
                        'flag1': flag1,
                        'str_date': str_date,
                        'flag2': flag2,
                        'date': date
                    })
                data[sp] = rows
        return data
    def _load_wel(self) -> dict:
        
        wel_path = next(self.model_workspace.glob("*.wel"))
        data = {}
        with open(wel_path, 'r') as f:
            # Skip header lines (assume lines starting with # or until first non-header line)
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip().startswith('#') and re.match(r'\d+\s+Sp', line):
                    f.seek(pos)
                    break
            # Now at first stress period
            while True:
                header = f.readline()
                if not header:
                    break
                header = header.strip()
                if not header:
                    continue
                m = re.match(r'(\d+)\s+(Sp\d+)', header)
                if not m:
                    continue
                nrows, sp = int(m.group(1)), int(m.group(2).split('Sp')[1])-1
                rows = []
                for _ in range(nrows):
                    row = f.readline()
                    if not row:
                        break
                    parts = row.strip().split()
                    # Handle tags with spaces (assume tag is all between flux and str_date)
                    if len(parts) < 6:
                        continue
                    layer = int(parts[0])
                    row_num = int(parts[1])
                    col_num = int(parts[2])
                    flux = float(parts[3])
                    # tag may have spaces, str_date is always last
                    str_date = parts[-1]
                    tag = ' '.join(parts[4:-1])
                    # Convert str_date (yyyy_mm) to pandas datetime
                    try:
                        date = pd.to_datetime(str_date, format='%Y_%m')
                    except Exception:
                        date = pd.NaT
                    rows.append({
                        'layer': layer,
                        'row': row_num,
                        'column': col_num,
                        'flux': flux,
                        'tag': tag,
                        'str_date': str_date,
                        'date': date
                    })
                data[sp] = rows
        return data
        
        
class FaultBuilder:
    def __init__(self, model_workspace):
        self.model_workspace = Path(model_workspace)
        self.model = load_model_structure(self.model_workspace)
        self.hfb_data = self._load_hfb()

    def _load_hfb(self) -> dict:
        """
        Load HFB data from a file with the following format:
        - First line: number of reaches (int)
        - For each reach:
            - Header: reachname, "hfb", unit, count
            - Next 'count' lines: layer, row1, col1, row2, col2, hudchr
        Returns:
            dict: {reachname: [ {layer, row1, col1, row2, col2, hudchr}, ... ], ...}
        """
        hfb_path = next(self.model_workspace.glob("*.hfb"))
        hfb_data = {}
        with open(hfb_path, 'r') as f:
            n_reaches = int(f.readline().strip())
            for _ in range(n_reaches):
                header = f.readline().strip().split(',')
                reachname = header[0].strip()
                count = int(header[3].strip())
                hfb_list = []
                for _ in range(count):
                    parts = f.readline().strip().split()
                    hfb_list.append({
                        'layer': int(parts[0]),
                        'row1': int(parts[1]),
                        'col1': int(parts[2]),
                        'row2': int(parts[3]),
                        'col2': int(parts[4]),
                        'hudchr': float(parts[5]),
                        'reach': reachname
                    })
                hfb_data[reachname] = hfb_list
        return hfb_data

    @property
    def dataframe(self):
        """
        Return HFB data as a pandas DataFrame, similar to mnw and wel data.
        """
        import pandas as pd
        records = []
        for reach, rows in self.hfb_data.items():
            for row in rows:
                rec = row.copy()
                rec['reach'] = reach
                records.append(rec)
        return pd.DataFrame(records)

    def to_csv(self, path, **kwargs):
        """Write the DataFrame to a CSV file."""
        self.dataframe.to_csv(path, **kwargs)
    
    
    
class GeneralHeadBuilder:
    def __init__(self, model_workspace):
        self.model_workspace = Path(model_workspace)
        self.model = load_model_structure(self.model_workspace)
        self.ghb = self._load_ghb()

    def _load_ghb(self):
        ghb_path = next(self.model_workspace.glob("*.ghb"))

        ghb = {
            "parameters": {},
            "stress_period_data": {}
        }

        with open(ghb_path, "r") as f:

            # -----------------------------
            # PARAMETER DEFINITIONS
            # -----------------------------
            
            line = f.readline().strip()
            if "#" in line:
                line = f.readline().strip() 
            parts = line.split()

            ghb["parameters"]["IGHB"] = int(parts[0])
            ghb["parameters"]["IPAKCB"] = int(parts[1])
            

            
            # -----------------------------
            # STRESS PERIOD DATA
            # -----------------------------
            
            for stress_period in range(self.model.dis.nper):
                nghb = int(f.readline().split()[0])
                rows = []
                for _ in range(nghb):
                    parts = f.readline().split()
                    rows.append({
                            "layer": int(parts[0]),
                            "row": int(parts[1]),
                            "col": int(parts[2]),
                            "bhead": float(parts[3]),
                            "cond": float(parts[4]),
                            "aux": parts[5:] if len(parts) > 5 else []
                        })

                    ghb["stress_period_data"][stress_period] = rows

            

        return ghb
    
    # ------------------------------------------------------------------
    # Pretty DataFrame
    # ------------------------------------------------------------------
    @property
    def dataframe(self):
        records = []

        for sp, rows in self.ghb["stress_period_data"].items():
            for r in rows:
                rec = r.copy()
                rec["stress_period"] = sp
                records.append(rec)

        df = pd.DataFrame(records)

        # Optional: sort for readability
        df = df.sort_values(
            ["stress_period", "layer", "row", "col"]
        ).reset_index(drop=True)

        return df

    def to_csv(self, path, **kwargs):
        self.dataframe.to_csv(path, index=False, **kwargs)
        
        
def _active_mask(model, row, col):
    """
    Return boolean array of length nlay indicating whether each layer
    is active at (row, col).
    Supports both idomain (MF6) and ibound (MF2005/NWT).
    """
    nlay = model.dis.nlay

    if hasattr(model, "idomain") and model.idomain is not None:
        # MODFLOW 6
        idom = model.idomain.array[:, row, col]
        return idom > 0

    if hasattr(model, "bas6") and model.bas6 is not None:
        # MODFLOW-2005 / NWT
        ib = model.bas6.ibound.array[:, row, col]
        return ib != 0

    # fallback: assume active (last resort)
    return np.ones(nlay, dtype=bool)

        
def _row_col_from_xy(model, x: float, y: float):
    """
    Return (row, col) for a modelgrid at the given x, y.
    Uses modelgrid.intersect with a couple of safe fallbacks.
    """
    
    sb = SpatialBuilder(model, crs)
    grid = sb._build_grid_gdf()
    if grid is None:
        raise ValueError("Model has no modelgrid; cannot locate x,y.")


    return row_col_from_grid_gdf(grid, x, y)

def row_col_from_grid_gdf(grid_gdf, x, y):
    pt = Point(x, y)

    hit = grid_gdf[grid_gdf.geometry.contains(pt)]
    if len(hit) == 1:
        r = int(hit.iloc[0]["row"]) - 1
        c = int(hit.iloc[0]["col"]) - 1
        return r, c

    # If on boundary or none found, pick nearest centroid
    cent = grid_gdf.geometry.centroid
    idx = cent.distance(pt).idxmin()
    r = int(grid_gdf.loc[idx, "row"]) - 1
    c = int(grid_gdf.loc[idx, "col"]) - 1
    return r, c


def layer_elevations_at_xy(model_workspace, x: float, y: float):
    """
    Get layer top/bottom elevations for the cell containing (x, y).
    Returns a DataFrame with columns: layer, row, col, top, bottom, thickness.
    """
    model = load_model_structure(model_workspace)
    row, col = _row_col_from_xy(model, x, y)
    row -= 1
    col -= 1
    top = model.dis.top.array[row, col]
    botm = model.dis.botm.array[:, row, col]

    nlay = model.dis.nlay
    layer_top = np.empty(nlay, dtype=float)
    layer_top[0] = top
    layer_top[1:] = botm[:-1]
    active = _active_mask(model, row, col)

    df = pd.DataFrame(
        {
            "layer": np.arange(1, nlay + 1),
            "row": row,
            "col": col,
            "top": layer_top,
            "bottom": botm,
            "active": active,
        }
    )

    # 🔥 drop inactive layers here
    df = df.loc[df.active].copy()

    df["thickness"] = df["top"] - df["bottom"]
    df.drop(columns="active", inplace=True)
    return df


def upper_lower_layer_elevations(
    upper_model_ws, lower_model_ws, x: float, y: float
):
    """
    Convenience wrapper to get layer elevations from both upper and lower models.
    """
    frames = []
    for name, ws in [("upper", upper_model_ws), ("lower", lower_model_ws)]:
        df = layer_elevations_at_xy(ws, x, y)
        df.insert(0, "model", name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def read_sgp_polygon(shp_path: str=Path('gis/shp/reference/i08_B118_v6_2.shp')) -> gpd.GeoDataFrame:
    poly = gpd.read_file(shp_path)
    poly = poly.loc[
        poly.Basin_Su_1.isin(
            ['COACHELLA VALLEY - SAN GORGONIO PASS']
        )
    ]
    if poly.crs is None:
        raise ValueError("Shapefile has no CRS; assign one before continuing.")
    return poly.to_crs(crs)



def plot_layer_elevations(
    df,
    targetname,
    figsize=(2.2, 6),
    line_width=3,
    text_pad=0.02,
    model_colors = {
        "upper": "#1f77b4",  # blue
        "lower": "#d62728",  # red
    },
):
    """
    Plot vertical layer elevations (hlines) for a single model cell.
    Assumes inactive layers are already filtered out.
    """

    sub = df.copy()
    if sub.empty:
        raise ValueError(f"No active layers to plot for {targetname}")
    
    
    def add_depth_axis(ax, land_surface_m):
        def elev_to_depth(z):
            return land_surface_m - z

        def depth_to_elev(d):
            return land_surface_m - d

        dax = ax.secondary_yaxis(
            "left",
            functions=(elev_to_depth, depth_to_elev),
        )
        dax.set_ylabel("Depth below ground (m)")
        dax.spines["left"].set_position(("outward", 40))
        return dax


    # ensure proper top/bottom ordering
    sub["z_top"] = sub[["top", "bottom"]].max(axis=1)
    sub["z_bot"] = sub[["top", "bottom"]].min(axis=1)

    # stable ordering
    sub = sub.sort_values(["model", "layer"])
    sub["x"] = range(len(sub))

    fig, ax = plt.subplots(figsize=figsize)

    for _, r in sub.iterrows():
        color = model_colors.get(r["model"], "k")

        ax.hlines(
            y=[r["z_top"], r["z_bot"]],
            xmin=-100,
            xmax=100,
            linewidth=line_width,
            color=color,
        )

        z_mid = 0.5 * (r["z_top"] + r["z_bot"])
        label = f'{r["model"]} L{r["layer"]}'
        ax.text(
            r["x"] + text_pad,
            z_mid,
            label,
            va="center",
            ha="left",
            fontsize=8,
            color=color,
        )

    ax.set_xticks([])
    ax.set_ylabel("Elevation (m)")
    ax.set_title(targetname, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xlim(-5, sub["x"].max() + 25)

    plt.tight_layout()
    return fig, ax






def get_usgs_layer_elevations(main_model_ws):
    gw_sites = gpd.read_file(
        Path("observations/head/shp") / "usgs_monitoring_wells.shp"
    )
    gw_sites = gw_sites.to_crs(crs)
    
    
    from shapely.geometry import Point
    basin = read_sgp_polygon()
    
    df_records = []
    for tn in gw_sites.targetname.unique():
        centroid = gw_sites.loc[gw_sites.targetname==tn,'geometry'].centroid
        x,y = centroid.x.item(), centroid.y.item()
        
        pt = gpd.GeoSeries([Point(x, y)], crs=basin.crs)
        inside = basin.contains(pt.iloc[0]).any()
        
        if inside:
            print(f'{tn} is in basin and is being processed.')
            df_elev = upper_lower_layer_elevations(
                main_model_ws / "upper", main_model_ws / "lower",
                x,y 
            )
            df_elev['targetname'] = tn
            plot_layer_elevations(
                    df_elev,
                    tn
            )
            df_records.append(df_elev)
            
    elevs = pd.concat(df_records)
    
    
def compute_indio_gradients():
    # -----------------------------
    # INPUTS
    # -----------------------------
    obs = pd.read_csv(
        Path("observations/head") / "usgs_observed_head_raw.csv",
        index_col = 0
    )
    gw_sites = gpd.read_file(
        Path("observations/head/shp") / "usgs_monitoring_wells.shp"
    )
    gw_sites = gw_sites.to_crs(crs)
    
    rc_dict = {
        '003S003E08L': (109,269),
        '003S003E09M': (111,274)
    }
    
    hds = flopy.utils.HeadFile(
        next(Path('models/calibration/2021 calibrated model/lower').glob('*.hds'))
    )
    
    simulated = pd.read_csv(Path('models/calibration/2021 calibrated model/lower/sim_head.csv'),
                            index_col=0,
                            parse_dates=True)
    sim = pd.concat([simulated[simulated.columns[simulated.columns.str.contains(sitename)]]for sitename in rc_dict.keys()] ,axis=1) 
    
    # -----------------------------
    # OBSERVED: ALL PAIRS
    # -----------------------------
    
    site_dict = {}
    for site_name in rc_dict.keys():
        allsites = gw_sites.loc[
            gw_sites.targetname.str.startswith(site_name)
        ].copy()
        allsites["site_group"] = site_name
        site_dict[site_name] = allsites

    # unpack
    site_a, site_b = site_dict.keys()
    df_a = site_dict[site_a]
    df_b = site_dict[site_b]
    
    pt_a = gw_sites.loc[gw_sites.targetname.str.contains(site_a)].geometry.iloc[0]
    pt_b = gw_sites.loc[gw_sites.targetname.str.contains(site_b)].geometry.iloc[0]

    distance = pt_a.distance(pt_b)
    print(f"Distance = {distance:.2f} {gw_sites.crs.axis_info[0].unit_name}")
    distance_ft = distance * 3.208

    # cartesian join
    obs_pair_df = (
        df_a.assign(_key=1)
            .merge(df_b.assign(_key=1), on="_key", suffixes=("_a", "_b"))
            .drop(columns="_key")
    )
    
    # ensure datetime
    obs['datetime'] = pd.to_datetime(obs['datetime'])
    obs['date'] = obs['datetime'].dt.floor('D')   # or .dt.
    # split obs by site group
    obs_a = obs[obs.targetname.str.startswith(site_a)].copy()
    obs_b = obs[obs.targetname.str.startswith(site_b)].copy()

    # cartesian join on time
    obs_ts_pairs = (
        obs_a
        .merge(
            obs_b,
            on='date',
            suffixes=('_a', '_b')
        )
    )

    # compute head difference
    obs_ts_pairs['dh_obs'] = (
        obs_ts_pairs['head_ft_a'] - obs_ts_pairs['head_ft_b']
    )

    # label pairs
    obs_ts_pairs['pair_label'] = (
        obs_ts_pairs['targetname_a'] + ' ↔ ' +
        obs_ts_pairs['targetname_b']
    )

    
    # -----------------------------
    # SIMULATED:
    # -----------------------------

    
    dts = [pd.Timedelta(t,"D") + pd.to_datetime("1969-12-13") for t in hds.get_times()]
    sim = sim[sim.columns[sim.columns.str.contains('Lay1')]]
    sim['hdiff'] = sim.diff
        

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)

    for pair, g in obs_ts_pairs.groupby('pair_label'):
        ax.plot(
            g['date'],
            g['dh_obs'] / distance_ft,
            color='steelblue',
            alpha=0.25,
            linewidth=1,
            label=pair
        )

    
    ax.plot(
        sim.index, 
        sim.hdiff / distance_ft,
        color='firebrick'
    )    
    # ax.axhline(0, color='k', lw=1)
    ax.set_ylabel('Observed Δh/Δx (ft/ft)')
    ax.grid(True)
    # ax.legend()
    ax.set_title(f'Observed head difference time series\n{site_a} ↔ {site_b}')

    plt.show()
    
    fig.savefig(
        Path('observations/head/indio gradient.png')
    )
    
    
    
def compute_indio_boundary_xsectional_area():
    cells = pd.read_csv(
        Path('observations/indio boundary rowcol.csv')
    )
    
    model = load_model_structure(
        Path('models/calibration/2021 calibrated model/lower')
    )
    
    def compute_lay1_area(r,c,model):
        top = model.dis.top.array[r-1,c-1]
        bot = model.dis.botm.array[0,r-1,c-1]
        
        dz = top - bot 
        
        dx = 150
        
        return dz*dx 
    
    area = 0 
    for idx in cells.index:
        row,col = cells.loc[idx,['row','column']]
        area += compute_lay1_area(row,col,model) 
    
    area_m2 = area / (3.208**2)
    return area,area_m2
    
    
    
    
    
    
    
    