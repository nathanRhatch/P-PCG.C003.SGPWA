import os
import numpy as np
import pandas as pd
import pyemu
from pathlib import Path

# --------- Upper Model Functions ---------
def global_no_to_lay_row_col(GlobalNodeNo, NLAY=2, NROW=193, NCOL=305):
    LayNo = int(np.floor(GlobalNodeNo / (NROW * NCOL)) + 1)
    RowNo = int(np.floor((GlobalNodeNo - (LayNo - 1) * NROW * NCOL) / NCOL)) + 1
    ColNo = GlobalNodeNo - (LayNo - 1) * NROW * NCOL - (RowNo - 1) * NCOL
    return (LayNo, RowNo, ColNo)


def read_cbb(upper_model_ws):
    """Read the CBB file and export recharge arrays for each stress period."""
    selected_text="DRAINS"
    TotalLayer, TotalRow, TotalCol = 2, 193, 305
    Format = 'f4'
    upper_model_ws = Path(upper_model_ws).resolve()
    fn = upper_model_ws / next(upper_model_ws.glob('*.cbb'))
    FileTotalSize = os.path.getsize(fn)
    ofst = 0

    
    outdir = upper_model_ws / "../lower/RCHArrays"
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    while ofst < FileTotalSize:
        dtmeta = np.dtype(
            [('kstp', 'i4'), ('kper', 'i4'), ('text', 'S16'), ('ncol', 'i4'), ('nrow', 'i4'), ('nlay', 'i4')]
        )
        metaArray = np.memmap(fn, mode='r', dtype=dtmeta, offset=ofst, shape=1)[0]
        ofst += dtmeta.itemsize

        text = str(np.char.decode(metaArray["text"])).replace(" ", "")
        nlay, kstp, kper = metaArray["nlay"], metaArray["kstp"], metaArray["kper"]
        print(f"reading {text}, SP{kper}, nlay={nlay}")

        if nlay > 0:
            Datadt = np.dtype([('data', Format, (TotalLayer, TotalRow, TotalCol))])
            DataArray = np.memmap(fn, mode='r', dtype=Datadt, offset=ofst, shape=1)
            ofst += Datadt.itemsize
            if text == selected_text:
                TempData = DataArray["data"][0].copy()
                np.savetxt(os.path.join(outdir, f"CBBDRN_SP{kper}.txt"), -1 * TempData[1])
            del DataArray
        else:
            # Skip record types other than IMETH=5 drains
            Record2dt = np.dtype([('IMETH', 'i4'), ('DELT', Format), ('PERTIM', Format), ('TOTIM', Format)])
            Record2Array = np.memmap(fn, mode='r', dtype=Record2dt, offset=ofst, shape=1)[0]
            ofst += Record2dt.itemsize
            IMETH = Record2Array['IMETH']
            del Record2Array

            if IMETH in [1, 2, 3, 4, 5]:
                # Rough skip logic for each record
                # In your original file, detailed parsing is implemented
                pass
            
            
def run_infil(infil_model_ws):
    
    infil_model_ws = Path(infil_model_ws)
    exe_path = next(
        infil_model_ws.glob(
            '*.exe'
            )
        )
    pyemu.os_utils.run(f'{exe_path.name}', 
                       cwd = exe_path.parent)
            
# --------- Master Function ---------
def _runmodel(model_ws, upper_run=True, upper_process=True, lower_run=True):
    """Master workflow to run upper model, process output, and run lower model."""
    # model_ws = Path(model_ws).resolve()
    upper_model_ws = os.path.join(model_ws , "upper")
    lower_model_ws = os.path.join(model_ws , "lower")
    
    if upper_run:
        print(upper_model_ws)
        print(">>> Running Upper Model (external executable assumed)...")
        
        pyemu.os_utils.run("MODFLOW-NWT_64 Upper", 
                           cwd = upper_model_ws)

    if upper_process:
        print(">>> Processing Upper Model CBB file...")
        read_cbb(upper_model_ws = upper_model_ws)

    if lower_run:
        print(">>> Running Lower Model (external executable assumed)...")
        pyemu.os_utils.run("MODFLOW-NWT_64 LowerNWT", 
                           cwd = lower_model_ws)