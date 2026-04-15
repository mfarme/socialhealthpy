"""
get_adi() — primary user-facing function.
Orchestrates Census fetch + ADI calculation, with optional geometry.
"""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd

from .api import get_census_key
from .calculate_adi import calculate_adi
from .census_fetch import fetch_raw_census


def get_adi(
    geography: str,
    year: int,
    dataset: str = "acs5",
    state: str | list[str] | None = None,
    county: str | list[str] | None = None,
    geoid: list[str] | None = None,
    zcta: list[str] | None = None,
    geometry: bool = False,
    keep_indicators: bool = False,
    raw_data_only: bool = False,
    key: str | None = None,
) -> pd.DataFrame:
    """
    Area Deprivation Index (ADI) and Berg Indices (ADI-3) for US geographies.

    Parameters
    ----------
    geography : str
        One of "state", "county", "tract", "block group", "zcta".
    year : int
        Year of Census data.
    dataset : str
        "acs5" (default), "acs3", "acs1", or "decennial".
    state : str or list[str], optional
        State name(s), abbreviation(s), or 2-digit FIPS code(s).
        Cannot be used with `geoid`.
    county : str or list[str], optional
        County name(s) or 3-digit FIPS code(s).
        Requires exactly one state. Cannot be used with `geoid`.
    geoid : list[str], optional
        Custom reference population as GEOID list (2-/5-/11-/12-digit strings).
        Cannot be used with `state`, `county`, or `zcta`.
    zcta : list[str], optional
        ZCTA filter (1–5 digit strings). Requires geography="zcta".
    geometry : bool
        If True, returns a GeoDataFrame with shapefile geometry. Default False.
    keep_indicators : bool
        If True, include the 15 indicator columns in output. Default False.
    raw_data_only : bool
        If True, skip ADI calculation and return raw census variables. Default False.
    key : str, optional
        Census API key. Falls back to sociome.set_census_key() or CENSUS_API_KEY env var.

    Returns
    -------
    pd.DataFrame (or geopandas.GeoDataFrame if geometry=True).
    ADI/ADI-3 columns: ADI, Financial_Strength, Economic_Hardship_and_Inequality,
    Educational_Attainment. Zero-household areas have NaN ADI.
    Factor loadings in df.attrs["loadings"].
    """
    # Normalize geography alias
    geography = geography.strip()
    if geography == "zip code tabulation area":
        geography = "zcta"

    _valid_geos = {"state", "county", "tract", "block group", "zcta"}
    if geography not in _valid_geos:
        raise ValueError(f"geography must be one of {_valid_geos}")

    _valid_datasets = {"acs5", "acs3", "acs1", "decennial"}
    if dataset not in _valid_datasets:
        raise ValueError(f"dataset must be one of {_valid_datasets}")

    if dataset == "decennial" and year not in (1990, 2000, 2010, 2020):
        raise ValueError("decennial year must be 1990, 2000, 2010, or 2020")

    if geoid is not None and (state is not None or county is not None or zcta is not None):
        raise ValueError("geoid cannot be used with state, county, or zcta.")

    if county is not None and geoid is not None:
        raise ValueError("county cannot be used with geoid.")

    if geography != "zcta" and zcta is not None:
        raise ValueError('zcta filter requires geography="zcta".')

    if key is None:
        key = get_census_key()

    print(f"Fetching {dataset.upper()} {year} data at {geography} level...")

    raw_data = fetch_raw_census(
        geography=geography,
        year=year,
        dataset=dataset,
        state=state,
        county=county,
        geoid=geoid,
        zcta=zcta,
        key=key,
    )

    if raw_data.empty:
        warnings.warn("No data returned from Census API.")
        return raw_data

    if raw_data_only:
        return raw_data

    result = calculate_adi(raw_data, keep_indicators=keep_indicators)

    if geometry:
        result = _attach_geometry(result, geography, year, dataset, key)

    return result


def _attach_geometry(
    df: pd.DataFrame,
    geography: str,
    year: int,
    dataset: str,
    key: str | None,
) -> "geopandas.GeoDataFrame":
    """Fetch TIGER/Line shapefiles and merge with ADI results."""
    try:
        import geopandas as gpd
    except ImportError:
        raise ImportError("geopandas required for geometry=True. pip install geopandas")

    geo_map = {
        "state": "state",
        "county": "county",
        "tract": "tract",
        "block group": "block-group",
        "zcta": "zcta520",
    }
    geo_key = geo_map.get(geography, geography)

    # Try fetching from Census TIGER/Line GeoJSON endpoint
    tiger_year = year if year >= 2010 else 2010
    base = f"https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_Census{tiger_year}/MapServer"

    # Simpler: use Census cartographic boundary files
    tiger_base = "https://www2.census.gov/geo/tiger"
    cb_year = tiger_year

    geo_url_map = {
        "state": f"https://www2.census.gov/geo/tiger/TIGER{cb_year}/STATE/tl_{cb_year}_us_state.zip",
        "county": f"https://www2.census.gov/geo/tiger/TIGER{cb_year}/COUNTY/tl_{cb_year}_us_county.zip",
    }

    # For simplicity, use cartographic boundaries from Census
    cb_base = "https://www2.census.gov/geo/tiger/GENZ{year}/shp"
    geo_cb = {
        "state": f"https://www2.census.gov/geo/tiger/GENZ{cb_year}/shp/cb_{cb_year}_us_state_500k.zip",
        "county": f"https://www2.census.gov/geo/tiger/GENZ{cb_year}/shp/cb_{cb_year}_us_county_500k.zip",
    }

    url = geo_cb.get(geography)
    if url is None:
        warnings.warn(
            f"geometry=True not yet supported for geography={geography!r}. "
            "Returning plain DataFrame."
        )
        return df

    try:
        gdf_geo = gpd.read_file(url)
        # Normalize GEOID column
        if "GEOID" not in gdf_geo.columns:
            if "STATEFP" in gdf_geo.columns and "COUNTYFP" in gdf_geo.columns:
                gdf_geo["GEOID"] = gdf_geo["STATEFP"] + gdf_geo["COUNTYFP"]
            elif "STATEFP" in gdf_geo.columns:
                gdf_geo["GEOID"] = gdf_geo["STATEFP"]

        gdf_geo = gdf_geo[["GEOID", "geometry"]].drop_duplicates("GEOID")
        merged = gdf_geo.merge(df, on="GEOID", how="right")
        return merged
    except Exception as e:
        warnings.warn(f"Could not attach geometry: {e}. Returning plain DataFrame.")
        return df
