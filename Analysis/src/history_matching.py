#!/usr/bin/env python
"""
history_matching.py - PEST++IES setup for San Gorgonio Pass groundwater model
==============================================================================

Self-contained script for setting up, running, and deploying PEST++IES
history matching on the SGP extended model (1970 - WY2025, 669 SPs).

Observation Groups (4):
  simhead      (35% phi)  Direct head targets at monitoring wells
  head_trend   (20% phi)  Year-over-year head change (dh/dt)
  rolling_avg  (20% phi)  12/36/60 month rolling average heads
  lateral_diff (25% phi)  Head differences between well pairs

Parameters (57 total, zone-based only):
  Lower model:
    Kh multiplier per layer (3), Vka multiplier per layer (3)
    HFB fault conductivity per PVAL zone (18)
    GHB conductance scale (1), GHB head offset (1 + temporal)
    UZF scaling per Kh zone (9), UZF Vk multiplier per Kh zone (9)
  Upper model:
    RCH scaling factor (1)
    SFR inflow multiplier per group (6)
    SFR streambed conductance per group (6)

Usage:
  # From the Analysis/ directory:
  python src/history_matching.py setup    # Build PEST template directory
  python src/history_matching.py run      # Run PEST++IES (local)
  python src/history_matching.py deploy   # Deploy to cluster

Configuration is at the top of the file -- edit paths and settings there.
"""
import os
import sys
import shutil
import platform
import socket
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure sibling modules in src/ are importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

# ============================================================
# CONFIGURATION -- edit these for your environment
# ============================================================

setup=True
history_matching=False
use_condor=False

# Model workspace (the extended model directory)
ORG_D = os.path.join("pest","org")

# PEST template directory (will be created/overwritten)
TEMPLATE_D = os.path.join("pest","template2")

# Master directory for PEST results
MASTER_D = "pest/master"

# Ensemble settings
if not use_condor:
    
    NUM_REALS = 8       # number of realizations (= cluster workers)
    NOPTMAX = 2           # max IES iterations
    N_WORKERS = 4
    SIGMA_RANGE = 4       # prior bounds represent ±4σ (95% CI)
else:
    NUM_REALS = 168       # number of realizations (= cluster workers)
    N_WORKERS = 168
    NOPTMAX = 5           # max IES iterations
    SIGMA_RANGE = 4       # prior bounds represent ±4σ (95% CI)

# Model executable
MODEL_EXE = "mfnwt"

# PEST++ executable
PESTPP_EXE = "pestpp-ies"

# Observation phi allocation
PHI_GROUPS = {
    "simhead":      0.35,   # direct heads
    "head_trend":   0.20,   # annual head change
    "rolling_avg":  0.20,   # rolling average heads
    "lateral_diff": 0.25,   # lateral head differences
}

DEFAULT_WELL_WEIGHT = 1.0

# Default observation uncertainties
DEFAULT_SIGMA_HEAD = 1.  # ft
DEFAULT_SIGMA_DIFF = 0.5  # ft



# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def prep_bins(dest_path, src_path="bin", get_only=None):
    """Copy platform-specific executables to destination."""
    if get_only is None:
        get_only = []
    plat = platform.platform().lower()
    if "linux" in plat:
        bin_path = os.path.join(src_path, "linux")
    elif "darwin" in plat or "macos" in plat:
        bin_path = os.path.join(src_path, "mac")
    else:
        bin_path = os.path.join(src_path, "win")

    if not os.path.isdir(bin_path):
        print(f"  WARNING: bin directory {bin_path} not found, skipping")
        return

    files = os.listdir(bin_path)
    if get_only:
        files = [f for f in files if f.split(".")[0] in get_only]
    for f in files:
        dst = os.path.join(dest_path, f)
        if os.path.exists(dst):
            try:
                os.remove(dst)
            except OSError:
                continue
        shutil.copy2(os.path.join(bin_path, f), dst)
        


def transfer_obs(dest_path, obs_dir="observations"):
    """Copy observation data files into the PEST workspace."""
    obs_files = [
        "observations/obs_head.csv",
        "observations/obs_lookup.csv",
        "observations/head/usgs_observed_head_raw.csv",
        "observations/head/head_lookup_rowcol.csv",
    ]
    for f in obs_files:
        if os.path.isfile(f):
            shutil.copy2(f, os.path.join(dest_path, os.path.basename(f)))


# ============================================================
# OBSERVATION EXTRACTION (called by forward_run.py)
# ============================================================
# These functions are defined in pest_observations.py and will be
# copied into the PEST workspace. They are called after each
# forward model run to extract simulated observation equivalents.
#
# See pest_observations.py for full implementations:
#   extract_sim_heads(ws='.')        -> sim_head.csv
#   extract_head_trends(ws='.')      -> sim_head_trends.csv
#   extract_rolling_avg_heads(ws='.') -> sim_rolling_avg.csv
#   extract_lateral_diffs(ws='.')    -> sim_lateral_diff.csv


# ============================================================
# SETUP: Build PEST template directory
# ============================================================

def setup_pst(
    org_d=ORG_D,
    t_d=TEMPLATE_D,
    num_reals=NUM_REALS,
    post_run=True,
):
    """
    Build a PEST++IES template directory from the model workspace.

    Steps:
      1. Load MODFLOW model via flopy
      2. Create PstFrom workspace
      3. Register 4 observation groups
      4. Register zone-based parameters
      5. Draw prior ensemble
      6. Optionally run a forward pass (noptmax=0) to verify
      7. Set observation weights and values
    """
    import flopy
    import pyemu

    print("=" * 60)
    print("PEST++IES Setup for SGP Lower Model")
    print("=" * 60)

    if os.path.exists(t_d):
        shutil.rmtree(t_d)

    # ---- Load model ----
    nam_files = [f for f in os.listdir(org_d) if f.lower().endswith(".nam") and f.startswith("l")]
    assert len(nam_files) == 1, f"Expected 1 NAM file, found {len(nam_files)} in {org_d}"
    print(f"Loading model: {nam_files[0]} from {org_d}")
    m = flopy.modflow.Modflow.load(nam_files[0], model_ws=org_d, load_only=['dis','bas6'])
    dts = pd.to_datetime(m.start_datetime) + pd.to_timedelta(
        np.cumsum(m.dis.perlen.array), unit="d"
    )

    # ---- Create PstFrom ----
    pf = pyemu.utils.PstFrom(
        org_d, t_d,
        remove_existing=True,
        zero_based=True,
        start_datetime=m.start_datetime,
        spatial_reference=m.modelgrid,
    )

    # Copy executables and observation data
    prep_bins(pf.new_d, get_only=[PESTPP_EXE, MODEL_EXE])
    transfer_obs(pf.new_d)

    # Copy observation extraction module
    for pyfile in ["pest_observations.py", "history_matching.py"]:
        src = os.path.join("src", pyfile) if os.path.isfile(os.path.join("src", pyfile)) else pyfile
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(pf.new_d, pyfile))

    # ---- Temporal correlation structure (for GHB head offsets) ----
    tempv = pyemu.geostats.ExpVario(contribution=1.0, a=365 * 1.5)
    tempgs = pyemu.geostats.GeoStruct(variograms=tempv, name="temporal")

    # ===========================================================
    # OBSERVATIONS
    # ===========================================================
    print("\n--- Registering observations ---")
    _add_observations(pf)

    # ===========================================================
    # PARAMETERS
    # ===========================================================
    print("\n--- Registering parameters ---")
    ib = m.bas6.ibound.array
    _add_parameters(pf, ib, dts, tempgs)

    # ===========================================================
    # BUILD PST
    # ===========================================================
    print("\n--- Building PST file ---")
    pf.extra_py_imports.append("flopy")
    pf.extra_py_imports.append("warnings")
    pf.mod_sys_cmds.append(f"{MODEL_EXE} {nam_files[0]}")

    pst = pf.build_pst(version=None)

    # Draw prior ensemble
    print(f"Drawing {num_reals} prior realizations (sigma_range={SIGMA_RANGE})...")
    pe = pf.draw(num_reals=num_reals, sigma_range=SIGMA_RANGE)
    pe.enforce()
    pe.to_binary(os.path.join(pf.new_d, "prior.jcb"))

    # PEST++ options
    pst.pestpp_options["ies_par_en"] = "prior.jcb"
    pst.pestpp_options["ies_include_base"] = True
    pst.pestpp_options["ies_update_by_reals"] = False
    pst.pestpp_options["ies_save_binary"] = True
    # pst.pestpp_options["overdue_giveup_fac"] = 2.0
    pst.pestpp_options["ies_drop_conflicts"] = True # drop bad obs
    pst.pestpp_options["ies_num_reals"] = num_reals
    pst.control_data.noptmax = NOPTMAX
    
    

    pst.write(os.path.join(pf.new_d, "pest.pst"), version=2)

    # Patch forward_run.py to suppress warnings
    _patch_forward_run(pf.new_d)

    # ---- Optional: verification forward run ----
    if post_run:
        print("\n--- Running forward pass (noptmax=0) ---")
        pst.control_data.noptmax = 0
        pst.write(os.path.join(pf.new_d, "pest.pst"), version=2)
        pyemu.os_utils.run(f"{PESTPP_EXE} pest.pst", cwd=pf.new_d)

    # ---- Set weights and observed values ----
    print("\n--- Setting observation weights ---")
    set_weights(pf.new_d)

    print("\n" + "=" * 60)
    print(f"Setup complete. Template directory: {t_d}")
    print(f"Parameters: {pst.npar}, Observations: {pst.nobs}")
    print(f"Realizations: {num_reals}, Max iterations: {NOPTMAX}")
    print("=" * 60)


def _add_observations(pf):
    """Register all 4 observation groups with PstFrom."""
    from pest_observations import (
        create_sim_head_csv,
        extract_sim_heads,
        extract_head_trends,
        extract_rolling_avg_heads,
        extract_lateral_diffs,
    )

    create_sim_head_csv(pf.new_d)
    
    # Group 1: Direct heads (35% phi)
    hdf = extract_sim_heads(pf.new_d)
    pf.add_py_function("src/pest_observations.py", "create_sim_head_csv(ws='.')", is_pre_cmd=False)
    pf.add_py_function("src/pest_observations.py", "extract_sim_heads(ws='.')", is_pre_cmd=False)
    pf.add_observations(
        "sim_head.csv", index_cols=["datetime"], use_cols=hdf.columns.tolist(),
        obsgp="simhead", prefix="simhead", ofile_sep=","
    )
    print(f"  simhead: {len(hdf.columns)} wells × {len(hdf)} time steps")

    # Group 2: Head trends (20% phi)
    trends = extract_head_trends(pf.new_d)
    pf.add_py_function("src/pest_observations.py", "extract_head_trends(ws='.')", is_pre_cmd=False)
    pf.add_observations(
        "sim_head_trends.csv", index_cols=["date"], use_cols=trends.columns.tolist(),
        obsgp="head_trend", prefix="head_trend", ofile_sep=","
    )
    print(f"  head_trend: {len(trends.columns)} wells × {len(trends)} years")

    # Group 3: Rolling averages (20% phi)
    ravg = extract_rolling_avg_heads(pf.new_d)
    pf.add_py_function("src/pest_observations.py", "extract_rolling_avg_heads(ws='.')", is_pre_cmd=False)
    pf.add_observations(
        "sim_rolling_avg.csv", index_cols=["date"], use_cols=ravg.columns.tolist(),
        obsgp="rolling_avg", prefix="rolling_avg", ofile_sep=","
    )
    print(f"  rolling_avg: {len(ravg.columns)} columns × {len(ravg)} quarters")

    # Group 4: Lateral differences (25% phi)
    ldiff = extract_lateral_diffs(pf.new_d)
    pf.add_py_function("src/pest_observations.py", "extract_lateral_diffs(ws='.')", is_pre_cmd=False)
    pf.add_observations(
        "sim_lateral_diff.csv", index_cols=["date"], use_cols=ldiff.columns.tolist(),
        obsgp="lateral_diff", prefix="lateral_diff", ofile_sep=","
    )
    print(f"  lateral_diff: {len(ldiff.columns)} pairs × {len(ldiff)} time steps")


def _add_parameters(pf, ib, dts, tempgs):
    """Register all zone-based parameters with PstFrom."""

    # ---- Hydraulic properties: Kh, Vka (per layer, constant multiplier) ----
    for tag, bnd in {"l_hk": [0.1, 10.0, 1e-2, 1e3], "l_vk": [0.1, 10.0, 1e-4, 1e2]}.items():
        lb, ub, ult_lb, ult_ub = bnd
        files = [f for f in os.listdir(pf.new_d) if tag in f.lower() and f.endswith(".txt")]
        for f in files:
            # Extract layer number from filename
            try:
                k = int("".join(c for c in f.split("lay")[1].split(".")[0] if c.isdigit())) - 1
            except (IndexError, ValueError):
                continue
            if k >= ib.shape[0]:
                continue
            kib = ib[k, :, :]
            pf.add_parameters(
                f, par_type="constant", transform="log", zone_array=kib,
                lower_bound=lb, upper_bound=ub, ult_lbound=ult_lb, ult_ubound=ult_ub,
                par_name_base=f"{tag}-cn_k:{k}", pargp=f"{tag}-cn-k:{k}",
            )
            print(f"  {tag} layer {k+1}: constant multiplier [{lb}, {ub}]")
            
            arr = np.loadtxt( os.path.join(pf.new_d, f) )
            for n,value in enumerate(np.unique(arr)):
                arr_copy = arr.copy()
                arr_copy[arr_copy==value] = 1
                arr_copy[arr_copy!=value] == 0
                pf.add_parameters(
                    f, par_type="constant", transform="log", zone_array=arr_copy,
                    lower_bound=lb, upper_bound=ub, ult_lbound=ult_lb, ult_ubound=ult_ub,
                    par_name_base=f"{tag}-cn-zon{n}_k:{k}", pargp=f"{tag}-cn-zon{n}-k:{k}",
                )
                print(f"  {tag} layer {k+1}, zone {n}: constant multiplier [{lb}, {ub}]")
                
            

    # ---- GHB conductance: single constant scale factor ----
    # ghb_files = [f for f in os.listdir(pf.new_d) if "GHB" in f and f.endswith(".dat")]
    # if ghb_files:
    #     pf.add_parameters(
    #         ghb_files, par_type="constant", transform="log",
    #         lower_bound=0.1, upper_bound=10.0, ult_lbound=1e-3, ult_ubound=1e4,
    #         par_name_base="ghbcond-cn-alltimes", pargp="ghbcond-cn-alltimes",
    #         index_cols=[0, 1, 2], use_cols=[4],
    #     )
    #     print(f"  ghb_cond: constant scale [{0.1}, {10.0}]")

    #     # ---- GHB head: constant offset + temporally varying ----
    #     pf.add_parameters(
    #         ghb_files, par_type="constant", transform="none", par_style="a",
    #         lower_bound=-5, upper_bound=5, ult_lbound=-20, ult_ubound=20,
    #         par_name_base="ghbhead-cn-alltimes", pargp="ghbhead-cn-alltimes",
    #         index_cols=[0, 1, 2], use_cols=[3],
    #     )
    #     print(f"  ghb_head: constant offset [-5, +5] ft")

    #     for f in ghb_files:
    #         try:
    #             kper = int(f.split(".")[0].split("_")[1])
    #         except (IndexError, ValueError):
    #             continue
    #         pf.add_parameters(
    #             f, par_type="constant", transform="none",
    #             lower_bound=-5, upper_bound=5, ult_lbound=-20, ult_ubound=20,
    #             par_name_base=f"ghbhead-cn_kper:{kper}", pargp="ghbhead-cn_kper",
    #             datetime=dts[kper], geostruct=tempgs,
    #             index_cols=[0, 1, 2], use_cols=[3],
    #         )
    #     print(f"  ghb_head: {len(ghb_files)} temporally varying offsets")

    # ---- HFB: per PVAL zone (TODO when PVAL template is wired) ----
    # NOTE: HFB parameters are adjusted via PVAL.txt, which requires
    # a template file approach. For now, document the zones.
    # The 18 PVAL zones are: BANCAB, CAB_1, CAB_EAST, GARNET_EAST,
    # GARNET_WEST, COACH_ONE-FOUR, COACH_BAR, WBAN, WBAN_2, EBAN,
    # BBench, PCANYN, MCANYN, NECAB, SBAN
    print(f"  hfb: 18 PVAL zones (requires template file -- TODO)")
    pval_file = next((Path(pf.new_d)).glob('l_pval*'))
    # pf.add_parameters(
    #     pval_file, par_type="constant", transform="log", par_name_base="hfb-pval",
    #     index_cols=[0], use_cols=[1], upper_bound=10, lower_bound=0.1, 
    #     ult_ubound=1e0, ult_lbound=1e-7,  skip_rows=1
    # )

    # ---- UZF: scaling + Vk per Kh zone (TODO when UZF template is wired) ----
    print(f"  uzf: 9 Kh zones × 2 params (requires template file -- TODO)")
    for tag, bnd in {"uzf-kv": [0.1, 10.0, 1e-2, 1e3], "vka": [0.1, 10.0, 1e-4, 1e2]}.items():
        lb, ub, ult_lb, ult_ub = bnd
        files = [f for f in os.listdir(pf.new_d) if tag in f.lower() and f.endswith(".txt")]
        for f in files:
            # Extract layer number from filename
            try:
                k = int("".join(c for c in f.split("Lay")[1].split(".")[0] if c.isdigit())) - 1
            except (IndexError, ValueError):
                continue
            if k >= ib.shape[0]:
                continue
            kib = ib[k, :, :]
            pf.add_parameters(
                f, par_type="constant", transform="log", zone_array=kib,
                lower_bound=lb, upper_bound=ub, ult_lbound=ult_lb, ult_ubound=ult_ub,
                par_name_base=f"{tag}-cn_k:{k}", pargp=f"{tag}-cn-k:{k}",
            )
            print(f"  {tag} layer {k+1}: constant multiplier [{lb}, {ub}]")
            
            arr = np.loadtxt( os.path.join(pf.new_d, f) )
            for n,value in enumerate(np.unique(arr)):
                arr_copy = arr.copy()
                arr_copy[arr_copy==value] = 1
                arr_copy[arr_copy!=value] == 0
                pf.add_parameters(
                    f, par_type="constant", transform="log", zone_array=arr_copy,
                    lower_bound=lb, upper_bound=ub, ult_lbound=ult_lb, ult_ubound=ult_ub,
                    par_name_base=f"{tag}-cn-zon{n}_k:{k}", pargp=f"{tag}-cn-zon{n}-k:{k}",
                )
                print(f"  {tag} layer {k+1}, zone {n}: constant multiplier [{lb}, {ub}]")
                
    
    
    # ---- RCH: scaling factor (TODO when upper model template is wired) ----
    print(f"  rch: 1 scaling factor (requires upper model template -- TODO)")
    rch_files = [f for f in os.listdir(pf.new_d) if tag in f.lower() and f.endswith(".txt")]

    # ---- SFR: 6 inflow groups + 6 conductance groups (TODO) ----
    print(f"  sfr: 6 inflow + 6 conductance groups (requires SFR template -- TODO)")


def _patch_forward_run(ws):
    """Add warnings suppression to forward_run.py."""
    fwd_path = os.path.join(ws, "forward_run.py")
    if not os.path.isfile(fwd_path):
        return

    with open(fwd_path, "r") as f:
        lines = f.readlines()

    # Add warnings block at the top if not present
    if not any("warnings.simplefilter(" in L for L in lines):
        block = [
            "import warnings\n",
            "warnings.simplefilter(action='ignore', category=FutureWarning)\n",
            "warnings.simplefilter(action='ignore', category=DeprecationWarning)\n",
            "warnings.simplefilter(action='ignore', category=UserWarning)\n",
            "M_TO_FT = 1.0 / 0.3048\n",
            "AF_TO_M3 = 1233.48184\n",
            "\n",
            f"LATERAL_PAIRS = {LATERAL_PAIRS!r}\n",
            "\n",
        ]
        # Insert after imports
        insert_at = 0
        for i, L in enumerate(lines):
            if L.strip().startswith(("import ", "from ")):
                insert_at = i + 1
        lines = lines[:insert_at] + block + lines[insert_at:]

        with open(fwd_path, "w") as f:
            f.writelines(lines)

LATERAL_PAIRS = [
    # --- Long-range: full basin flow path (W to E) ---
    ("002S001W27L001S", "003S003E07M001S", "fullbasin_W_to_FinglePt"),      # n=126, col 96->252
    ("002S001W27L001S", "003S003E07D001S", "fullbasin_W_to_FinglePt_N"),    # n=51, col 96->253
    ("003S001W12E001S", "003S003E08A001S", "midbasin_to_east"),             # n=34, col 113->272

    # --- Medium: sub-basin segments ---
    ("003S001W03K003S", "003S001E07E001S", "west_Banning_gradient"),         # n=482, col 97->123
    ("003S001W03K002S", "003S001E07E001S", "west_Banning_gradient_2"),       # n=375, col 99->123
    ("002S001W27L001S", "003S001W12K001S", "Beaumont_to_mid"),              # n=129, col 96->121
    ("003S001W12B002S", "003S001E17C001S", "mid_to_Banning_E"),             # n=167, col 119->138
    ("003S001W12K001S", "003S001E17C001S", "mid_to_Banning_E_2"),           # n=160, col 121->138
    ("002S001W27L001S", "003S001W12B002S", "Beaumont_area"),                # n=118, col 96->119
    ("002S001W27L001S", "002S001W35J003S", "Beaumont_to_NobleCrk"),         # n=114, col 96->112
    ("002S001W34A002S", "003S001W12K001S", "NobleCrk_to_mid"),              # n=119, col 101->121

    # --- Short: cross-fault / local gradients ---
    ("003S001W01N001S", "003S001E07E001S", "cross_fault_central"),          # n=232, col 113->123
    ("003S001W12E001S", "003S001E07E001S", "cross_fault_central_2"),        # n=195, col 113->123
    ("003S001E18D001S", "003S001E17C001S", "Banning_local_E"),              # n=93, col 124->138
    ("003S001E18B001S", "003S001E17C001S", "Banning_local_W"),              # n=86, col 130->138
    ("003S001E18D001S", "003S001E18A001S", "cross_SBAN"),                   # n=81, col 124->134
    ("003S001E18C001S", "003S001E18A001S", "cross_SBAN_2"),                 # n=76, col 126->134

    # --- Fingle Point area (critical constriction, outflow control) ---
    ("003S003E07M001S", "003S003E08M001S", "FP_07M_to_08M"),               # n=194, across constriction
    ("003S003E07M001S", "003S003E08A001S", "FP_07M_to_08A"),               # n=71, N side
    ("003S003E08A001S", "003S003E08M001S", "FP_08A_to_08M"),               # n=71, N-S at east end
    ("003S003E07D001S", "003S003E07M001S", "FP_07D_to_07M"),               # n=54, NW approach
    ("003S003E07D001S", "003S003E08A001S", "FP_07D_to_08A"),               # n=52, N diagonal
    ("003S003E07D001S", "003S003E08M001S", "FP_07D_to_08M"),               # n=47, long diagonal
    ("003S001E08M001S", "003S003E07M001S", "Banning_to_FP_07M"),           # n=37, long-range 754ft diff
    ("003S002E11H001S", "003S003E08L001S", "FP_11H_to_08L"),              # n=23, approach from Cabazon
    ("003S003E08L001S", "003S003E09M001S", "FP_08L_to_09M_nested"),       # n=26, east of constriction
    ("003S002E11H001S", "003S003E09M001S", "FP_11H_to_09M"),              # n=24, full Cabazon-Indio span
]

# ============================================================
# WEIGHTS: Set observation values and weights
# ============================================================

def set_weights(
    ws,
    obs_csv="usgs_observed_head_raw.csv",
    lookup_csv="head_lookup_rowcol.csv",
):
    """
    Set observation weights and values in pest.pst.

    For each observation group:
      - Match simulated targets to real observations
      - Set obsval from observed data
      - Set weight based on group-specific logic
      - Adjust group weights to achieve target phi allocation
    """
    import pyemu

    pst_path = os.path.join(ws, "pest.pst")
    pst = pyemu.Pst(pst_path)
    obs = pst.observation_data

    # Load observed data
    obs_path = os.path.join(ws, obs_csv)
    if os.path.isfile(obs_path):
        obs_raw = pd.read_csv(obs_path, parse_dates=["datetime"])
        obs_raw = obs_raw.loc[obs_raw.head_ft > -9000]
    else:
        print(f"  WARNING: {obs_csv} not found in {ws}")
        obs_raw = pd.DataFrame()

    # Initialize all weights to 0
    obs["weight"] = 0.0

    # For each group, set weights for observations that have matching data
    for grp in PHI_GROUPS:
        grp_obs = obs.loc[obs.obgnme == grp]
        # Simple approach: set uniform weight=1 for all obs in group
        # The adjust_weights call below will normalize to target phi
        obs.loc[obs.obgnme == grp, "weight"] = 1.0
        print(f"  {grp}: {len(grp_obs)} observations, weight=1.0")

    # Zero-weight nodata sentinel values (-9999) so they don't affect phi
    nodata_mask = obs["obsval"] <= -9000
    obs.loc[nodata_mask, "weight"] = 0.0
    n_nodata = nodata_mask.sum()
    if n_nodata > 0:
        print(f"  Zeroed weight on {n_nodata} nodata observations (obsval <= -9000)")

    # Adjust weights to achieve target phi allocation
    pst.observation_data = obs
    weight_dict = {grp: frac * obs.shape[0] for grp, frac in PHI_GROUPS.items()}
    pst.adjust_weights(obsgrp_dict=weight_dict)

    pst.write(pst_path, version=2)
    print(f"  Weights written to {pst_path}")


# ============================================================
# RUN: Execute PEST++IES locally
# ============================================================

def run_local(
    t_d=TEMPLATE_D,
    m_d=MASTER_D,
    num_workers=4,
):
    """Run PEST++IES locally with multiple workers."""
    import pyemu

    print(f"Running PEST++IES: {num_workers} local workers")
    pyemu.os_utils.start_workers(
        t_d,
        PESTPP_EXE,
        "pest.pst",
        num_workers=num_workers,
        worker_root=".",
        master_dir=m_d,
        reuse_master=False,
    )


# ============================================================
# DEPLOY: Run on cluster
# ============================================================


def prep_worker(org_d, new_d, pestpp="ies"):
    if os.path.exists(new_d):
        shutil.rmtree(new_d)
    shutil.copytree(org_d, new_d)
    exts = ["jcb", "rei", "hds", "cbc", "ucn", "cbb", "ftl", "m3d", "tso", "ddn", "png"]

    files = [f for f in os.listdir(new_d) if f.lower().split('.')[-1] in exts]
    if pestpp=="ies":
        files = [f for f in files if "prior" not in f]
    # elif pestpp=="opt":
    # elif pestpp=="mou":
    #     files = [f for f in files if f != "par_stack.jcb" if f != "initial_dvpop.jcb"]
    for f in files:
        os.remove(os.path.join(new_d, f))

def condor_submit(t_d,pstfile,conda_zip='geopy38.tar.gz',subfile='condor.sub',workerfile='worker.sh',
                  executables=[],request_memory=4000,request_disk='12g',port=4200,num_workers=71, pestpp='ies'):
    """
    :param t_d: path to t_d
    :param pstfile: name of pest control file
    :param conda_zip: conda-pack zip file
    :param subfile: condor submit file name
    :param workerfile: condor worker file name
    :param executables: any executables in the t_d that might need permissions changed
    :param request_memory: memory to request for each job
    :param request_disk: disk space
    :param port: port number, should be same as the one used when running the master
    :param num_workers: number of workers to start
    :return:
    """

    if not os.path.join(conda_zip):
        str = f'conda-pack dir {conda_zip} does not exist\n ' + f'consider running conda-pack while in your conda env\n'
        AssertionError(str)
    conda_base = conda_zip.replace(".tar.gz","")

    # should probably remove to remove tmp files to make copying faster...

    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd,'temp')):
        shutil.rmtree(os.path.join(cwd,'temp'))
    shutil.copytree(os.path.join(cwd,t_d),'temp')

    # zip t_d
    os.system(f'tar cfvz temp.tar.gz temp')

    if not os.path.exists('log'):
        os.makedirs('log')


    # write worker file
    worker_f = open(os.path.join(cwd,workerfile),'w')
    worker_lines = ['#!/bin/sh\n',
                    '\n',
                    '# make conda-pack dir\n',
                    f'mkdir {conda_base}\n',
                    f'tar -xf {conda_zip} -C {conda_base}\n',
                    '\n',
                    '# unzip temp\n',
                    'tar xzf temp.tar.gz\n',
                    'cd temp\n',
                    '\n',
                    '# add python to path (relative)\n',
                    f'export PATH=../{conda_base}/bin:$PATH\n',
                    # f'source ../{conda_base}/bin/activate\n'
                    'python -c "print(\'python is working\')"\n',
                    'which python',
                    '\n']

    if len(executables) > 0:
        worker_lines += ['# make sure executables have permissions\n'] + [f'chmod +x {exe}\n' for exe in executables]

    worker_lines += ['\n',
                     f'./pestpp-{pestpp} {pstfile} /h $1:$2\n']

    worker_f.writelines(worker_lines)
    worker_f.close()

    sub_f = open(os.path.join(cwd,subfile),'w')
    sublines = ['# never ever change this!\n',
                'notification = Never\n',
                '\n',
                "# just plain'ole vanilla for us!\n",
                'universe = vanilla\n',
                '\n',
                '# this will log all the worker stdout and stderr - make sure to mkdir a "./log" dir where ever\n',
                '# the condor_submit command is issued\n',
                'log = log/worker_$(Cluster).log\n',
                'output = log/worker_$(Cluster)_$(Process).out\n',
                'error = log/worker_$(Cluster)_$(Process).err\n',
                '\n', '# define what system is required\n',
                'requirements = ( (OpSys == "LINUX") && (Arch == "X86_64"))\n',
                '# how much mem each worker needs in mb\n',
                f'request_memory = {request_memory}\n',
                '\n',
                '# how many cpus per worker\n',
                'request_cpus = 1\n',
                '\n',
                '# how much disk space each worker needs in gb (append a "g")\n',
                f'request_disk = {request_disk}\n',
                '\n',
                '# the command to execute remotely on the worker hosts to start the condor "job"\n',
                f'executable = {workerfile}\n',
                '\n',
                '# the command line args to pass to worker.sh.  These are the 0) IP address/UNC name of the master host\n',
                '# and 1) the port number for pest comms.  These must in that order as they are used in worker.sh\n',
                '# ausdata-head1.cluster or 10.99.10.30 \n',
                f'arguments = ausdata-head1.cluster {port}\n',
                '\n',
                '# stream the info back to the log files\n',
                'stream_output = True\n',
                'stream_error = True\n',
                '\n',
                '# transfer the files to start the job\n',
                'should_transfer_files = YES\n',
                'when_to_transfer_output = ON_EXIT\n',
                '\n',
                '# the files to transfer before starting the job (in addition to the executable command file)\n',
                f'transfer_input_files = temp.tar.gz, {conda_zip}\n',
                '\n',
                '# number of workers to start\n',
                f'queue {num_workers}']
    sub_f.writelines(sublines)
    sub_f.close()

    os.system(f'condor_submit {subfile} > condor_jobID.txt')

    jobfn = open('condor_jobID.txt')
    lines = jobfn.readlines()
    jobfn.close()
    jobid = lines[1].split()[-1].replace('.','')
    print(f'{num_workers} job(s) submitted to cluster {jobid}.')

    return int(jobid)

def deploy_pestpp(m_d, t_d="pst_template", pestpp="ies", noptmax=100, num_workers=10,
                  worker_root='.', reuse_master=False,
                  pst_name="pest", num_reals=None,
                  overdue_giveup_fac=1e30,overdue_giveup_minutes=1e30, #save_binary=False,
                  freeze_on_fail=False, cleanup=True, local=True, use_condor=False, cclaptop=False,
				  executables=['mf2005','pestpp-ies','pestpp-opt'],
                  ):

    import pyemu 
    
    print('reading pest files')
    pst = pyemu.Pst(os.path.join(t_d, f"{pst_name}.pst"))
    pst.control_data.noptmax = noptmax
    #pst.pestpp_options["save_binary"] = save_binary
    pst.pestpp_options["panther_agent_freeze_on_fail"] = freeze_on_fail
    # pst.pestpp_options["ies_drop_conflicts"] = ies_drop_conflicts
    pst.pestpp_options["overdue_giveup_fac"] = overdue_giveup_fac
    pst.pestpp_options["overdue_giveup_minutes"] = overdue_giveup_minutes
    if num_reals is not None:
        pst.pestpp_options["ies_num_reals"] = num_reals
    pst.write(os.path.join(t_d, f'{pst_name}.pst'), version=2)

    if local != True:
        m_d = None

    if use_condor:
        print('using condor')
        prep_worker(org_d=t_d, new_d=t_d + "_clean", pestpp=pestpp)
        sock = socket.socket()
        sock.bind(('', 0))
        port = sock.getsockname()[1]
        sock.close()
        print('condor submitting')
        jobid = condor_submit(t_d=t_d + "_clean",
                              pstfile=f'{pst_name}.pst',
                              conda_zip='mesa.tar.gz',
                              subfile=f'{pst_name}.sub',
                              workerfile='worker.sh',
                              executables=executables,
                              request_memory=4000,
                              request_disk='10g', port=port,
                              num_workers=num_workers,pestpp=pestpp)
        print('JOBIID:',jobid)

        pyemu.os_utils.start_workers(t_d + "_clean",
                                     f'pestpp-{pestpp}',
                                     f'{pst_name}.pst',
                                     num_workers=0,
                                     worker_root=worker_root,
                                     port=port,
                                     local=local,
                                     reuse_master=reuse_master,
                                     master_dir=m_d,
                                     )

        if jobid is not None:
            # after run master is finished clean up condor by using condor_rm
            print(f'killing condor job {jobid}')
            os.system(f'condor_rm {jobid}')

    else:
        run_local(
            t_d=t_d,
            m_d=m_d,
            num_workers=num_workers,
        )
        
    return
# ============================================================
# MAIN: Command-line interface
# ============================================================

if __name__ == "__main__":
    if setup:
        setup_pst(
            org_d=ORG_D,
            t_d=TEMPLATE_D,
            num_reals=NUM_REALS,
            post_run=True,
        )

    elif history_matching:


        deploy_pestpp(
            m_d=MASTER_D, t_d = TEMPLATE_D,
            noptmax=NOPTMAX, num_workers=N_WORKERS, num_reals=NUM_REALS,
            use_condor=use_condor,
            freeze_on_faile=True
        )


