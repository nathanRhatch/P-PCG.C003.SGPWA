import flopy
import numpy as np
import pandas as pd
from pathlib import Path 
import re
import os
import geopandas as gpd 
import matplotlib.pyplot as plt
import shutil

from dotenv import load_dotenv

from src.get import load_model_structure
from src.spatial_utils import SpatialBuilder

ZONEDICT = {
        'UPPER SANTA ANA VALLEY - SAN TIMOTEO':1,
        'COACHELLA VALLEY - SAN GORGONIO PASS':2,
        'COACHELLA VALLEY - INDIO':3
    }

def make_zone_files(zone_dict=ZONEDICT):
    OUT_DIR = Path('models/zonebudget/template') 
    shp_out_dir = OUT_DIR / "shp"
    shp_out_dir.mkdir(exist_ok=True)
    
    bulletin118_shp = gpd.read_file(
        Path('gis/shp/reference/i08_B118_v6_2.shp')
    )
    
    zonedict = {
        'UPPER SANTA ANA VALLEY - SAN TIMOTEO':1,
        'COACHELLA VALLEY - SAN GORGONIO PASS':2,
        'COACHELLA VALLEY - INDIO':3
    }
    
    relevant_basins = bulletin118_shp.loc[
        bulletin118_shp.Basin_Su_1.isin(zonedict.keys()),['Basin_Su_1','geometry']
    ]
        
    
    base_model_ws = Path('models/calibration/2021 calibrated model')
    for model_source in ['upper','lower']:
        
        model = load_model_structure(
            base_model_ws / model_source
        )
        sb = SpatialBuilder(
            model,
            os.getenv('CRS') 
        )
        modelgrid = sb._build_grid_gdf()
        
        relevant_basins = relevant_basins.to_crs(modelgrid.crs)
        
        modelgrid = modelgrid.sjoin(relevant_basins, how='left', predicate='intersects')
        modelgrid['zone'] = modelgrid['Basin_Su_1'].map(zonedict)
        
        modelgrid.zone = modelgrid.zone.fillna(0)
        modelgrid.drop_duplicates(['row','col'],inplace=True)
        
        modelgrid.to_file(
            shp_out_dir / f"{model_source}.zones.shp"
        )
        
        zarr = np.reshape(
            modelgrid.zone.values, (model.dis.nrow,model.dis.ncol)
        )
        
        specific_out_dir = OUT_DIR / model_source
        specific_out_dir.mkdir(exist_ok=True) 
        
        for k in range(model.dis.nlay):
            np.savetxt(
                specific_out_dir / f"zonefile.{model_source}.k{k}.txt",
                zarr,
                fmt="%.0f"
            )
            
def prep_zonebudget(main_model_ws):
    main_model_ws = Path(main_model_ws) 
    
    zonebudget_template = Path("models/zonebudget/template")
    zb_exe_path = zonebudget_template / "zonbud.exe"
    
    for model_source in ["upper","lower"]:
        for fpath in (zonebudget_template / model_source).glob('*.txt'):
            shutil.copy2(
                zonebudget_template / model_source / fpath.name,
                main_model_ws / model_source / fpath.name
            )
        shutil.copy2(
            zonebudget_template / zb_exe_path.name,
            main_model_ws / model_source / zb_exe_path.name
        )
        
        model = load_model_structure(
            main_model_ws / model_source
        )
        nlay = model.dis.nlay
        nrow = model.dis.nrow 
        ncol = model.dis.ncol 
        
        with open(main_model_ws / model_source / "zonestructure.txt", 'w') as f:
            f.write("{} {} {}\n".format(nlay, nrow, ncol))
            for k in range(nlay):
                f.write(f"EXTERNAL () 1\n")
                f.write(f"zonefile.{model_source}.k{k}.txt\n")
        
        try:
            cbb_file = next((main_model_ws / model_source).glob('*.cbb'))
        except:
            TypeError, "CBB file does not exist"
            
        zonbud_input = "\n".join([
            "zonebud ZBLST CSV CSV2",      # listing file
            "{}".format(cbb_file.name),       # cell-by-cell budget file
            "",
            "zonestructure.txt",       # zone file
            "A"               
        ])
        input_file = main_model_ws / model_source / "zonbud.in"

        with open(input_file, "w") as f:
            f.write(zonbud_input)
            
def process_zonebudget(main_model_ws, units='AF'):
    assert units in ('AF')
    main_model_ws = Path(main_model_ws)

    if units == 'AF':
        conversion = 0.000810714
    
    model_start = pd.to_datetime( os.getenv('model_start') )

    interflow = pd.DataFrame()
    for model_source in ["upper", "lower"]:
        all_results = []
        ws = main_model_ws / model_source

        model = load_model_structure(ws)
        perlen = model.dis.perlen.array[:]
        perlen_map = dict(zip(np.arange(1,model.dis.nper+1),perlen))
        date_map = dict(zip(np.arange(1,model.dis.nper+1), [pd.Timedelta(dt-1,'D') + model_start for dt in np.cumsum(perlen)]))
        # ---- find ZoneBudget CSV
        try:
            zb_csv = next(ws.glob('*.2.csv')) 
        except StopIteration:
            raise FileNotFoundError(f"No ZoneBudget CSV found in {ws}")

        df = pd.read_csv(zb_csv)

        # Normalize column names
        df.columns = [c.strip().upper() for c in df.columns]
        # ---- identify FROM ZONE columns
        from_cols = [c for c in df.columns if c.startswith("FROM ZONE")]
        to_cols   = [c for c in df.columns if c.startswith("TO ZONE")]


        # Collect all flows for net calculation
        records = []
        for _, row in df.iterrows():
            to_zone = int(row["ZONE"])
            kper = row.get("PERIOD", row.get("KPER", None))
            for col in from_cols:
                from_zone = int(col.split()[-1])
                val = row[col]
                if pd.isna(val) or val == 0:
                    continue
                records.append({
                    "model": model_source,
                    "stress_period": kper,
                    "from_zone": from_zone,
                    "to_zone": to_zone,
                    "flow": val
                })

        interzone = pd.DataFrame(records)
        # Calculate net flows between each pair of zones for each stress period
        if not interzone.empty:
            # Add perlen and date columns for each record
            interzone['perlen'] = interzone['stress_period'].map(perlen_map)
            interzone['date'] = interzone['stress_period'].map(date_map)
            interzone['flow_'+units] = interzone['flow'] * interzone['perlen'] * conversion

            # Only keep valid zones
            valid_zones = set(ZONEDICT.values())
            interzone = interzone[
                interzone['from_zone'].isin(valid_zones) & interzone['to_zone'].isin(valid_zones)
            ]

            # Calculate net flow: (from X to Y) - (from Y to X) for each date
            net_records = []
            # Get all unique zone pairs (unordered, so (X,Y) == (Y,X))
            pairs = set()
            for x in valid_zones:
                for y in valid_zones:
                    if x != y:
                        pairs.add(tuple(sorted((x, y))))
            for (z1, z2) in pairs:
                for date in interzone['date'].unique():
                    fwd = interzone[(interzone['from_zone'] == z1) & (interzone['to_zone'] == z2) & (interzone['date'] == date)][f'flow_{units}'].sum()
                    rev = interzone[(interzone['from_zone'] == z2) & (interzone['to_zone'] == z1) & (interzone['date'] == date)][f'flow_{units}'].sum()
                    net = fwd - rev
                    # Map zone numbers to names
                    z1_name = [k.split('-')[-1] for k, v in ZONEDICT.items() if v == z1][0]
                    z2_name = [k.split('-')[-1] for k, v in ZONEDICT.items() if v == z2][0]
                    net_records.append({
                        'model': model_source,
                        'date': date,
                        'zone1': z1,
                        'zone2': z2,
                        'zone1_name': z1_name,
                        'zone2_name': z2_name,
                        f'net_flow_{units}': net
                    })
            interzone = pd.DataFrame(net_records)
        else:
            interzone = pd.DataFrame()
        
        

        # ---- drop zone 0 unless explicitly desired
        interzone = interzone.query("from_zone != 0 and to_zone != 0")
        interflow = pd.concat([interflow,interzone])
        
        all_results.append(interzone)

        interzone_df = pd.concat(all_results, ignore_index=True)
        interzone_df['perlen'] = interzone_df['stress_period'].map( perlen_map)
        interzone_df['date'] = interzone_df['stress_period'].map( date_map)
        
        interzone_df['flow_'+units] =interzone_df['flow']* interzone_df['perlen'] * conversion
        
        interzone_df['model'] = model_source
        
        
    
    # Summarize flows between each pair of zones for each model, per date
    summary_dfs = {}
    zonedict = ZONEDICT  # Use the global ZONEDICT
    for model_source in ["upper", "lower"]:
        model_df = interflow[interflow["model"] == model_source]
        # Group by from_zone, to_zone, and date, sum the flow for each period
        summary = (
            model_df.groupby(["from_zone", "to_zone", "date"])
            [f"flow_{units}"]
            .sum()
            .reset_index()
        ).set_index('date') 
        # Optionally, filter to only zone pairs in zonedict
        valid_zones = set(zonedict.values())
        summary = summary[
            summary["from_zone"].isin(valid_zones) & summary["to_zone"].isin(valid_zones)
        ]
        summary_dfs[model_source] = summary
    # summary_dfs["upper"] and summary_dfs["lower"] now contain the summaries per date
    return summary_dfs
    
            
def process_zonebudget(main_model_ws, units="AF"):
    assert units == "AF"
    conversion = 0.000810714  # m3/day → AF/day

    model_start = pd.to_datetime(os.getenv("model_start"))
    main_model_ws = Path(main_model_ws)
    
    out_dir = main_model_ws / "zonebudget"
    out_dir.mkdir(exist_ok=True)

    results = {}

    valid_zones = set(ZONEDICT.values()) - {0}

    for model_source in ["upper", "lower"]:
        ws = main_model_ws / model_source
        model = load_model_structure(ws)

        perlen = model.dis.perlen.array
        perlen_map = dict(enumerate(perlen, start=1))
        date_map = dict(
            enumerate(
                [model_start + pd.to_timedelta(d - 1, "D")
                 for d in np.cumsum(perlen)],
                start=1,
            )
        )

        zb_csv = next(ws.glob("*.2.csv"))
        df = pd.read_csv(zb_csv)
        df.columns = df.columns.str.strip().str.upper()

        from_cols = [c for c in df.columns if c.startswith("FROM ZONE")]

        records = []
        for _, row in df.iterrows():
            to_zone = int(row["ZONE"])
            kper = row.get("PERIOD", row.get("KPER"))

            if to_zone not in valid_zones:
                continue

            for col in from_cols:
                from_zone = int(col.split()[-1])
                if from_zone not in valid_zones:
                    continue

                q = row[col]
                if pd.isna(q) or q == 0:
                    continue

                records.append({
                    "from_zone": from_zone,
                    "to_zone": to_zone,
                    "kper": kper,
                    "flow": q,
                })

        flows = pd.DataFrame(records)
        if flows.empty:
            results[model_source] = flows
            continue

        flows["perlen"] = flows["kper"].map(perlen_map)
        flows["date"] = flows["kper"].map(date_map)
        flows[f"vol_{units}"] = flows["flow"] * flows["perlen"] * conversion

        # ---- NET FLOWS BETWEEN UNORDERED PAIRS
        flows["z1"] = flows[["from_zone", "to_zone"]].min(axis=1)
        flows["z2"] = flows[["from_zone", "to_zone"]].max(axis=1)

        flows["signed_vol"] = np.where(
            flows["from_zone"] == flows["z1"],
            flows[f"vol_{units}"],
            -flows[f"vol_{units}"],
        )

        net = (
            flows
            .groupby(["date", "z1", "z2"])["signed_vol"]
            .sum()
            .reset_index()
            .rename(columns={"signed_vol": f"net_flow_{units}"})
        )

        net["model"] = model_source
        net["zone1_name"] = net["z1"].map(
            {v: k.split("-")[-1] for k, v in ZONEDICT.items()}
        )
        net["zone2_name"] = net["z2"].map(
            {v: k.split("-")[-1] for k, v in ZONEDICT.items()}
        )

        results[model_source] = net
        
    total_interflow = pd.concat([zdf for _,zdf in results.items()])
    
    def aggregate_to_wy(df, value_col):
        df = df.copy()
        df["wateryear"] = np.where(
            df["date"].dt.month >= 10,
            df["date"].dt.year + 1,
            df["date"].dt.year
        )
        return (
            df.groupby(["wateryear", "model"])[value_col]
            .sum()
            .reset_index()
        )

    
    writer = pd.ExcelWriter(
        out_dir / "subbasin_interflow_summary.xlsx"
    )
    total_interflow.to_excel(writer, sheet_name='all flows')
    
    # ---- choose the two zone pairs explicitly
    pairs = (
        total_interflow[['z1', 'z2', 'zone1_name', 'zone2_name']]
        .drop_duplicates()
        .sort_values(['z1', 'z2'])
        .iloc[:2]   # <-- Z1→Z2 (top), Z2→Z3 (bottom)
    )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(13, 8),
        sharex=True
    )

    for ax, (_, pair) in zip(axes, pairs.iterrows()):
        z1, z2 = pair['z1'], pair['z2']
        z1_name, z2_name = pair['zone1_name'], pair['zone2_name']

        pair_df = total_interflow.loc[
            (total_interflow.z1 == z1) &
            (total_interflow.z2 == z2)
        ].copy()

        if pair_df.empty:
            continue

        # ---- water-year aggregation
        wy = aggregate_to_wy(pair_df, f"net_flow_{units}")

        # ---- pivot for stacked plotting
        plot_df = (
            wy.pivot(
                index="wateryear",
                columns="model",
                values=f"net_flow_{units}"
            )
            .fillna(0)
            .sort_index()
        )
        total_series = plot_df.sum(axis=1)

        pair_df.to_excel(writer, sheet_name=f"monthly {z1} to {z2}")
        plot_df.to_excel(writer, sheet_name=f"WY {z1} to {z2}")
        
        # ---- stacked area (signed values allowed)
        ax.stackplot(
            plot_df.index,
            plot_df.T.values,
            labels=plot_df.columns,
            alpha=0.8
        )
        ax.plot(
            total_series.index,
            total_series.values,
            color="black",
            linewidth=1.8,
            label="Total (Upper + Lower)",
            zorder=10
        )


        ax.axhline(0, linewidth=0.8)
        ax.set_ylabel(f"Net Flow ({units}/WY)")
        ax.set_title(f"Net Interbasin Flow: {z1_name} ⟶ {z2_name}")
        ax.grid(True, axis="y", linewidth=0.5)

    axes[-1].set_xlabel("Water Year")
    axes[0].legend(loc="upper left", frameon=False)

    fig.suptitle(
        "Interbasin Net Flow by Model (Water-Year Aggregated)",
        fontsize=15,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_dir / "interbasin_net_flow_WY.png", dpi=300)
    plt.close(fig)
    
    writer.close()

            
def run_single_zb(ws):
    import pyemu 
    pyemu.os_utils.run(
            "zonbud < zonbud.in",
            cwd=ws
        )
    
            
def run_zonebudget(main_model_ws):
    import pyemu 
    import multiprocessing as mp 
    
    with mp.Pool() as pool:
        results = pool.map(
            run_single_zb, 
            [main_model_ws / msource for msource in ['upper','lower']]
            )
        
        
if __name__ == "__main__":
    from src.run_model import _runmodel
    
    load_dotenv()
    
    main_model_ws = Path('models/calibration/2021 calibrated model')
    
    # _runmodel(main_model_ws)
    prep_zonebudget(main_model_ws)
    run_zonebudget(main_model_ws)
    process_zonebudget(main_model_ws)
    
        
        
        
        
        
        
        





