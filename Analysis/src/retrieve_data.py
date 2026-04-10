from __future__ import annotations

import requests
import geopandas as gpd
import pandas as pd
import geopandas as gpd 
from pathlib import Path
import os 

BASE = "https://api.waterdata.usgs.gov/ogcapi/v0"
S = requests.Session()
S.headers.update({
    "X-Api-Key": os.getenv("USGS_API_KEY")
})

def iter_ogc_items(url: str, params: dict | None = None, timeout: int = 60):
    """
    Generator that follows OGC API pagination via links[rel=next].
    Works for endpoints that page using `cursor` or `offset`.
    """
    next_url = url
    next_params = dict(params or {})
    while True:
        r = S.get(next_url, params=next_params, timeout=timeout)
        r.raise_for_status()
        js = r.json()

        feats = js.get("features", [])
        for f in feats:
            yield f

        next_link = None
        for link in js.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                next_link = link["href"]
                break

        if not next_link:
            break

        # Once the server gives us the next href, use it directly
        next_url = next_link
        next_params = {}  # href already includes paging token

def read_polygon(shp_path: str=Path('gis/shp/reference/i08_B118_v6_2.shp')) -> gpd.GeoDataFrame:
    poly = gpd.read_file(shp_path)
    poly = poly.loc[
        poly.Basin_Su_1.isin(
            ['UPPER SANTA ANA VALLEY - SAN TIMOTEO','COACHELLA VALLEY - SAN GORGONIO PASS','COACHELLA VALLEY - INDIO']
        )
    ]
    if poly.crs is None:
        raise ValueError("Shapefile has no CRS; assign one before continuing.")
    return poly.to_crs("EPSG:4326").dissolve()

def bbox_from_gdf(gdf: gpd.GeoDataFrame) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = gdf.total_bounds
    return (minx, miny, maxx, maxy)

def fetch_monitoring_locations_in_bbox(bbox, properties=None, extra_params=None):
    url = f"{BASE}/collections/monitoring-locations/items"
    params = {
        "f": "json",
        "bbox": ",".join(map(str, bbox)),
        # A conservative page size; server may cap it.
        "limit": 1000,
    }
    if properties:
        # per docs: properties=field1,field2,... reduces payload :contentReference[oaicite:10]{index=10}
        params["properties"] = ",".join(properties)
    if extra_params:
        params.update(extra_params)

    feats = list(iter_ogc_items(url, params=params))
    if not feats:
        return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

    gdf = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
    return gdf

def clip_points_to_polygon(points: gpd.GeoDataFrame, polygon: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    # Ensure both are same CRS
    points = points.to_crs(polygon.crs)
    # Spatial join within
    clipped = gpd.sjoin(points, polygon[["geometry"]], predicate="within", how="inner").drop(columns=["index_right"])
    return clipped

# ---- CQL helper for "IN list" POST queries (useful for many sites) ----
def cql_in_query(collection: str, property_name: str, values: list[str], limit: int = 10000):
    """
    POST a CQL2 JSON query with op=in (per USGS docs) :contentReference[oaicite:11]{index=11}
    """
    url = f"{BASE}/collections/{collection}/items?f=json&limit={limit}"
    payload = {
        "op": "in",
        "args": [
            {"property": property_name},
            values
        ]
    }
    headers = {"Content-Type": "application/query-cql-json"}
    r = S.post(url, json=payload, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()

def post_ogc_items(
    collection: str,
    cql_payload: dict,
    *,
    limit: int = 5000,
    timeout: int = 120,
    verbose: bool = False
):
    """
    POST CQL query to a USGS OGC collection and follow pagination.

    Returns
    -------
    list[dict]
        List of GeoJSON feature objects
    """
    url = f"{BASE}/collections/{collection}/items"

    headers = {
        "Content-Type": "application/query-cql-json",
        "User-Agent": "INTERA-groundwater-analysis/1.0 (contact: you@intera.com)",
    }

    params = {
        "f": "json",
        "limit": limit,
    }

    features = []
    next_url = url
    next_params = params.copy()

    while True:
        r = S.post(
            next_url,
            params=next_params,
            json=cql_payload,
            headers=headers,
            timeout=timeout
        )

        if verbose:
            print("POST", r.url, r.status_code)

        r.raise_for_status()
        js = r.json()

        batch = js.get("features", [])
        features.extend(batch)

        # OGC pagination
        next_link = next(
            (l["href"] for l in js.get("links", []) if l.get("rel") == "next"),
            None
        )

        if not next_link:
            break

        next_url = next_link
        next_params = {}  # href already contains cursor

    return features

def fetch_groundwater_field_measurements(
    site_ids: list[str],
    *,
    start: str = "2015-01-01",
    end: str = "2026-01-01",
    parameter_codes: list[str] | None = None,
    chunk_size: int = 200,
    limit: int = 5000,
):
    """
    Fetch groundwater field measurements for a list of monitoring location IDs.

    Returns
    -------
    pandas.DataFrame
    """

    all_features = []

    for i in range(0, len(site_ids), chunk_size):
        chunk = site_ids[i:i + chunk_size]

        args = [
            {
                "op": "in",
                "args": [
                    {"property": "monitoring_location_id"},
                    chunk
                ]
            },
            {
                "op": "between",
                "args": [
                    {"property": "datetime"},
                    f"{start}T00:00:00Z",
                    f"{end}T00:00:00Z"
                ]
            }
        ]

        if parameter_codes:
            args.append(
                {
                    "op": "in",
                    "args": [
                        {"property": "parameter_code"},
                        parameter_codes
                    ]
                }
            )

        cql = {
            "op": "and",
            "args": args
        }

        feats = post_ogc_items(
            collection="field-measurements",
            cql_payload=cql,
            limit=limit
        )

        all_features.extend(feats)

    if not all_features:
        return pd.DataFrame()

    return pd.json_normalize(all_features)


def fetch_gw_elevation_timeseries(
    site_ids: list[str],
    *,
    start: str = "2015-01-01",
    end: str = "2026-01-01",
    chunk_size: int = 100,
    limit: int = 5000,
):
    """
    Fetch groundwater elevation (NAVD88) time-series values
    using parameter_code = 62611.

    Returns
    -------
    pandas.DataFrame
    """
    all_features = []

    for i in range(0, len(site_ids), chunk_size):
        chunk = site_ids[i:i + chunk_size]

        cql = {
            "op": "and",
            "args": [
                {
                    "op": "in",
                    "args": [
                        {"property": "monitoring_location_id"},
                        chunk
                    ]
                },
                {
                    "op": "in",
                    "args": [
                        {"property": "parameter_code"},
                        ["62611"]
                    ]
                },
                {
                    "op": "between",
                    "args": [
                        {"property": "datetime"},
                        f"{start}T00:00:00Z",
                        f"{end}T00:00:00Z"
                    ]
                }
            ]
        }

        feats = post_ogc_items(
            collection="time-series-values",
            cql_payload=cql,
            limit=limit
        )

        all_features.extend(feats)

    if not all_features:
        return pd.DataFrame()

    df = pd.json_normalize(all_features)

    # Normalize column names for sanity
    rename_map = {
        "properties.monitoring_location_id": "site_id",
        "properties.datetime": "datetime",
        "properties.value": "gw_elev_navd88",
        "properties.parameter_code": "parameter_code",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Parse datetime safely
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    return df.sort_values(["site_id", "datetime"]).reset_index(drop=True)



def discover_gw_parameters(site_ids: list[str], chunk_size: int = 300):
    """
    Discover parameter codes available for groundwater sites.
    """
    all_features = []

    for i in range(0, len(site_ids), chunk_size):
        chunk = site_ids[i:i + chunk_size]

        cql = {
            "op": "in",
            "args": [
                {"property": "monitoring_location_id"},
                chunk
            ]
        }

        feats = post_ogc_items(
            collection="time-series-metadata",
            cql_payload=cql,
            limit=5000
        )

        all_features.extend(feats)

    if not all_features:
        return pd.DataFrame()

    df = pd.json_normalize(all_features)

    return (
        df[[
            "properties.monitoring_location_id",
            "properties.parameter_code",
            "properties.parameter_name",
            "properties.unit"
        ]]
        .drop_duplicates()
        .sort_values(["properties.parameter_code"])
    )

def ogc_id_to_nwis_site_no(ogc_id: str) -> str:
    return ogc_id.split("-")[-1]

def fetch_nwis_gw_elevation(
    site_nos: list[str],
    *,
    start: str = "1900-01-01",
    end: str = None
):
    """
    Fetch groundwater elevation (NAVD88) from legacy NWIS gwlevels service.
    Parameter code 62611.
    """
    url = "https://waterservices.usgs.gov/nwis/gwlevels/"

    params = {
        "format": "json",
        "sites": ",".join(site_nos),
        "parameterCd": "62611",
        "startDT": start,
    }
    if end:
        params["endDT"] = end

    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    js = r.json()

    records = []

    for ts in js.get("value", {}).get("timeSeries", []):
        site_no = ts["sourceInfo"]["siteCode"][0]["value"]

        for v in ts["values"][0]["value"]:
            records.append({
                "site_no": site_no,
                "datetime": v["dateTime"],
                "gw_elev_navd88": float(v["value"]) if v["value"] else None,
            })

    df = pd.DataFrame(records)
    if not df.empty:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")

    return df


def retrieve_sites():
    poly = read_polygon()
    bbox = bbox_from_gdf(poly)
    site_props = ["id", "monitoring_location_name", "site_type_code", "site_type"]
    sites_bbox = fetch_monitoring_locations_in_bbox(bbox, properties=site_props)
    
    
    sites_in_poly = clip_points_to_polygon(sites_bbox, poly)
    gw_sites = sites_in_poly.loc[sites_in_poly.site_type_code=="GW"]
    
    
    
    
    return gw_sites


def retrieve_gw_timeseries(gw_sites, start, end):
    site_ids = gw_sites["id"].dropna().unique().tolist()
    site_nos = [
                ogc_id_to_nwis_site_no(i)
                for i in site_ids
                ]
    
    gw_df = fetch_nwis_gw_elevation(
        site_nos,
        start = start, 
        end = end
    )
    
    return gw_df
    
    
def sangorgonio_retrieve():
    gw_sites = retrieve_sites()
    
    usgs_number_ids = gw_sites.id.apply(ogc_id_to_nwis_site_no)
    name_map = dict(
        zip(
            usgs_number_ids, gw_sites.monitoring_location_name
        )
    )
    
    df = retrieve_gw_timeseries(
        gw_sites,
        start="1970-01-01",
        end="2026-01-01"
    )
    
    df['targetname'] = df['site_no'].map(name_map)
    gw_sites.rename(
        columns={'monitoring_location_name':'targetname'},
        inplace=True 
    )
    
    df.rename(
        columns={'gw_elev_navd88':'head_ft'},
        inplace=True
    )
    df['head_m'] = df['head_ft'] * 0.3048
    df.drop(
        columns=['site_no'],
        inplace=True
    )
    
    out_dir = Path("observations/head")
    out_gis = out_dir / "shp"
    
    out_dir.mkdir(exist_ok=True)
    out_gis.mkdir(exist_ok=True)
    
    gw_sites.to_file(
        out_gis / "usgs_monitoring_wells.shp"
    )
    df.to_csv(
        out_dir / "usgs_observed_head_raw.csv"
    )
    
    return df, gw_sites 
    
    
def sangorgonio_clean(gw_sites):
    from src.spatial_utils import SpatialBuilder
    from src.make import load_model_structure
    
    model = load_model_structure(
        Path('models/calibration/2021 calibrated model/lower')
    )
    grid = SpatialBuilder(model,os.getenv('CRS'))._build_grid_gdf()
    
    grid['row'] +=1
    grid['col'] +=1
    
    gw_sites = gw_sites.to_crs(grid.crs).sjoin(grid)
    
    lookup = gw_sites[['id','targetname','row','col']]
    
    lookup.to_csv(
        Path("observations/head") / "head_lookup_rowcol.csv"
    )
        
    return lookup 
    
if __name__ == "__main__":
    
    df, gw_sites = sangorgonio_retrieve()
    lookup = sangorgonio_clean(gw_sites)
    
     
