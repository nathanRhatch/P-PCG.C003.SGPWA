# basic system operators
import shutil, os, datetime, sys, glob, re
from pathlib import Path
# must-haves
import numpy as np
import pandas as pd
# plotting
import seaborn as sns
import matplotlib.pyplot as plt 
import matplotlib as mpl 
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
# geospatial
import geopandas as gpd
# modflow/pest  
import flopy 
import pyemu
# getting rid of annoying stuff or adding little printers
from tqdm import tqdm 
tqdm.pandas()
import warnings
warnings.filterwarnings("ignore")


def extend_infil_inputs():
    pass


def extend_lower_inputs():
    pass

def extend_upper_inputs():
    
    
def _hydrographs_stats(model:str, model_ws:Path):
    assert model in ('lower','upper','infil')
    pass
    