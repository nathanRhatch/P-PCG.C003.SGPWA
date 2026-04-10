import pandas as pd 
import geopandas as gpd 
from pathlib import Path
from shapely.geometry import Polygon
from shapely.geometry import box



class SpatialBuilder:
    def __init__(self, model, crs):
        self.model = model
        self.grid = model.modelgrid
        self.crs = crs

        if self.grid is None or not hasattr(self.grid, "get_cell_vertices"):
            raise ValueError("Model must have a structured modelgrid with get_cell_vertices().")

        self.grid_gdf = self._build_grid_gdf()

    def _build_grid_gdf(self) -> gpd.GeoDataFrame:
        records = []
        for i in range(self.grid.nrow):
            for j in range(self.grid.ncol):
                verts = self.grid.get_cell_vertices(i, j)
                records.append({"row": i, "col": j, "geometry": Polygon(verts)})
        return gpd.GeoDataFrame(records, crs=self.crs)


