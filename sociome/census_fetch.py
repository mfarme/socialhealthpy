"""
Census API fetching — wraps the Census Bureau JSON API.
Mirrors sociome R package's get_tidycensus / make_partial_tidycensus_calls logic.
"""

from __future__ import annotations

import warnings
from typing import Any

import pandas as pd
import requests

from .api import get_census_key
from .variables import acs_vars, decennial_vars, resolve_state_fips, state_geoids

_CENSUS_BASE = "https://api.census.gov/data"

# ---------------------------------------------------------------------------
# Variable set selection  (mirrors R's acs_variables logic)
# ---------------------------------------------------------------------------

def _acs_var_set(year: int, dataset: str, geography: str) -> list[str]:
    """Return list of ACS variable codes for the given year/dataset/geography."""
    if year >= 2011:
        if year in (2015, 2016) and geography == "block group":
            col = "set2"
        elif year == 2011 and dataset == "acs5":
            col = "set3"
        else:
            col = "set1"
    elif year == 2010:
        col = "set5" if dataset == "acs5" else "set4"
    elif dataset == "acs1" and year >= 2008:
        col = "set6"
    else:
        col = "set7"

    return acs_vars.loc[acs_vars[col], "variable"].tolist()


def _decennial_var_list(year: int) -> list[str]:
    return decennial_vars.loc[decennial_vars["year"] == year, "variable"].tolist()


def _dec2010_acs_vars() -> list[str]:
    return acs_vars.loc[acs_vars["dec2010"], "variable"].tolist()


# ---------------------------------------------------------------------------
# Low-level Census API call
# ---------------------------------------------------------------------------

def _census_get(
    base_url: str,
    variables: list[str],
    for_clause: str,
    in_clause: str | None = None,
    key: str | None = None,
) -> pd.DataFrame:
    """
    Single GET to Census API. Returns wide DataFrame with GEOID + NAME + vars.
    Splits large variable lists into ≤49-var batches (Census limit = 50 incl NAME).
    """
    if key is None:
        key = get_census_key()

    # Census allows max 50 variables per call (including NAME/GEO_ID)
    BATCH = 49
    batches = [variables[i : i + BATCH] for i in range(0, len(variables), BATCH)]

    dfs: list[pd.DataFrame] = []
    for batch in batches:
        var_str = "NAME," + ",".join(batch)
        params: dict[str, Any] = {"get": var_str, "for": for_clause}
        if in_clause:
            params["in"] = in_clause
        if key:
            params["key"] = key

        resp = requests.get(base_url, params=params, timeout=60)
        try:
            resp.raise_for_status()
        except requests.HTTPError as e:
            raise RuntimeError(
                f"Census API error {resp.status_code}: {resp.text[:500]}"
            ) from e

        data = resp.json()
        cols = data[0]
        df = pd.DataFrame(data[1:], columns=cols)
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()

    # Merge batches on shared identifier columns
    id_cols = [c for c in dfs[0].columns if c not in variables]
    result = dfs[0]
    for extra in dfs[1:]:
        merge_on = [c for c in id_cols if c in extra.columns]
        result = result.merge(extra, on=merge_on, how="outer")

    return result


# ---------------------------------------------------------------------------
# Build GEOID + NAME columns
# ---------------------------------------------------------------------------

def _build_geoid(df: pd.DataFrame, geography: str) -> pd.DataFrame:
    """Add GEOID column from Census API geo-identifier columns."""
    cols = df.columns.tolist()

    if "GEO_ID" in cols:
        df = df.copy()
        df["GEOID"] = df["GEO_ID"].str.split("US").str[-1]
    elif geography == "state" and "state" in cols:
        df = df.copy()
        df["GEOID"] = df["state"]
    elif geography == "county" and "state" in cols and "county" in cols:
        df = df.copy()
        df["GEOID"] = df["state"] + df["county"]
    elif geography in ("tract", "block group") and "tract" in cols:
        df = df.copy()
        df["GEOID"] = df["state"] + df["county"] + df["tract"]
        if "block group" in cols:
            df["GEOID"] = df["GEOID"] + df["block group"]
    elif "zip code tabulation area" in cols:
        df = df.copy()
        df["GEOID"] = df["zip code tabulation area"]
    else:
        df = df.copy()
        df["GEOID"] = ""

    return df


# ---------------------------------------------------------------------------
# ACS endpoint helpers
# ---------------------------------------------------------------------------

def _acs_url(year: int, survey: str) -> str:
    survey_map = {"acs5": "acs5", "acs3": "acs3", "acs1": "acs1"}
    s = survey_map.get(survey, "acs5")
    return f"{_CENSUS_BASE}/{year}/acs/{s}"


def _for_in(geography: str, state_fips: str | None, county_fips: str | None) -> tuple[str, str | None]:
    """Return (for_clause, in_clause) for Census API."""
    geo_map = {
        "state": "state:*",
        "county": "county:*",
        "tract": "tract:*",
        "block group": "block%20group:*",
        "zcta": "zip%20code%20tabulation%20area:*",
    }
    for_clause = geo_map.get(geography, f"{geography}:*")

    in_clause = None
    if state_fips and geography not in ("state",):
        in_clause = f"state:{state_fips}"
        if county_fips and geography in ("tract", "block group"):
            in_clause += f" county:{county_fips}"

    return for_clause, in_clause


# ---------------------------------------------------------------------------
# Fetch all raw census data for one state+county combination
# ---------------------------------------------------------------------------

def _fetch_acs_state_county(
    year: int,
    dataset: str,
    geography: str,
    variables: list[str],
    state_fips: str | None,
    county_fips: str | None,
    key: str | None,
) -> pd.DataFrame:
    url = _acs_url(year, dataset)
    for_clause, in_clause = _for_in(geography, state_fips, county_fips)
    df = _census_get(url, variables, for_clause, in_clause, key)
    return df


def _fetch_decennial_state_county(
    year: int,
    sumfile: str,
    geography: str,
    variables: list[str],
    state_fips: str | None,
    county_fips: str | None,
    key: str | None,
) -> pd.DataFrame:
    sumfile_map = {"sf1": "sf1", "sf3": "sf3", "dhc": "dhc"}
    sf = sumfile_map.get(sumfile, sumfile)
    url = f"{_CENSUS_BASE}/{year}/dec/{sf}"
    for_clause, in_clause = _for_in(geography, state_fips, county_fips)
    df = _census_get(url, variables, for_clause, in_clause, key)
    return df


# ---------------------------------------------------------------------------
# Resolve state/county args to list of (state_fips, county_fips) pairs
# ---------------------------------------------------------------------------

def _resolve_state_county_pairs(
    geography: str,
    state,  # str | list[str] | None
    county,  # str | list[str] | None
    year: int,
    dataset: str,
    key: str | None,
) -> list[tuple[str | None, str | None]]:
    """
    Returns list of (state_fips, county_fips) pairs to iterate over.
    For state/county geography, returns a single pair.
    For tract/block group geography, returns one pair per county.
    """
    if geography in ("state", "zcta"):
        if state is None:
            return [(None, None)]
        states = [state] if isinstance(state, str) else list(state)
        fips_list = [resolve_state_fips(s) for s in states]
        return [(f, None) for f in fips_list]

    if geography == "county":
        if state is None:
            return [(None, None)]
        states = [state] if isinstance(state, str) else list(state)
        fips_list = [resolve_state_fips(s) for s in states]
        if county is not None:
            counties = [county] if isinstance(county, str) else list(county)
            if len(fips_list) != 1:
                raise ValueError("If county specified, exactly one state must be provided.")
            return [(fips_list[0], c.zfill(3) if c.isdigit() else c) for c in counties]
        return [(f, None) for f in fips_list]

    # tract / block group — need per-county calls
    if county is not None:
        counties_in = [county] if isinstance(county, str) else list(county)
        if state is None or (isinstance(state, list) and len(state) != 1):
            raise ValueError("If county specified, exactly one state must be provided.")
        sf = resolve_state_fips(state if isinstance(state, str) else state[0])
        return [(sf, c.zfill(3) if c.isdigit() else c) for c in counties_in]

    # No county — need to discover all counties in each state
    if state is None:
        state_fips_list = list(state_geoids.values())
    else:
        states = [state] if isinstance(state, str) else list(state)
        state_fips_list = [resolve_state_fips(s) for s in states]

    pairs = []
    for sf in state_fips_list:
        county_fips_list = _get_county_fips(year, dataset, sf, key)
        pairs.extend((sf, cf) for cf in county_fips_list)

    return pairs


def _get_county_fips(
    year: int, dataset: str, state_fips: str, key: str | None
) -> list[str]:
    """Preliminary call to get all county FIPS for a state."""
    if dataset == "decennial":
        # Use ACS5 for the county list
        url = _acs_url(year if year >= 2010 else 2010, "acs5")
        probe_var = "B01001_001"
    else:
        url = _acs_url(year, dataset)
        probe_var = "B01001_001"

    params: dict[str, Any] = {
        "get": f"NAME,{probe_var}",
        "for": "county:*",
        "in": f"state:{state_fips}",
    }
    if key:
        params["key"] = key

    resp = requests.get(url, params=params, timeout=60)
    try:
        resp.raise_for_status()
    except requests.HTTPError:
        return []

    data = resp.json()
    cols = data[0]
    df = pd.DataFrame(data[1:], columns=cols)
    return df["county"].tolist() if "county" in df.columns else []


# ---------------------------------------------------------------------------
# Main fetch function
# ---------------------------------------------------------------------------

def fetch_raw_census(
    geography: str,
    year: int,
    dataset: str,
    state=None,
    county=None,
    geoid: list[str] | None = None,
    zcta: list[str] | None = None,
    key: str | None = None,
) -> pd.DataFrame:
    """
    Fetch raw census variables needed for ADI/ADI-3 calculation.

    Returns wide DataFrame with GEOID, NAME, and all relevant census columns.
    Numeric columns are cast to float.
    """
    if key is None:
        key = get_census_key()

    # Validate geography
    valid_geos = {"state", "county", "tract", "block group", "zcta"}
    if geography not in valid_geos:
        raise ValueError(f"geography must be one of {valid_geos}")

    # Validate dataset
    valid_datasets = {"acs5", "acs3", "acs1", "decennial"}
    if dataset not in valid_datasets:
        raise ValueError(f"dataset must be one of {valid_datasets}")

    if dataset == "decennial" and year not in (1990, 2000, 2010, 2020):
        raise ValueError("decennial year must be 1990, 2000, 2010, or 2020")

    # Resolve geoid → state/county pairs
    geoid_filter: list[str] | None = None
    if geoid is not None:
        geoid_filter = [g.strip() for g in geoid]
        # Derive state/county pairs from GEOIDs
        state_from_geoid, county_from_geoid = _sc_from_geoids(
            geoid_filter, geography, year, dataset, key
        )
        state = state_from_geoid
        county = None
        # We'll filter by geoid after fetching

    # Build list of (state_fips, county_fips) to iterate over
    pairs = _resolve_state_county_pairs(geography, state, county, year, dataset, key)

    # Fetch data
    if dataset == "decennial":
        dfs = _fetch_decennial(geography, year, pairs, key)
    else:
        dfs = _fetch_acs(geography, year, dataset, pairs, key)

    if not dfs:
        return pd.DataFrame()

    result = pd.concat(dfs, ignore_index=True)

    # Build GEOID
    result = _build_geoid(result, geography)

    # Ensure NAME column
    if "NAME" not in result.columns:
        result["NAME"] = result.get("GEO_ID", result["GEOID"])

    # Deduplicate
    result = result.drop_duplicates(subset=["GEOID"])

    # Apply geoid filter
    if geoid_filter is not None:
        result = _filter_by_geoid(result, geoid_filter, geography)

    # Apply zcta filter
    if zcta is not None:
        zcta_patterns = [z.strip() for z in zcta]
        mask = result["GEOID"].apply(
            lambda g: any(g.startswith(p) for p in zcta_patterns)
        )
        result = result[mask]

    # Cast numeric
    skip = {"GEOID", "NAME", "GEO_ID", "state", "county", "tract",
            "block group", "zip code tabulation area"}
    for col in result.columns:
        if col not in skip:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    result = result.reset_index(drop=True)
    return result


def _fetch_acs(
    geography: str,
    year: int,
    dataset: str,
    pairs: list[tuple[str | None, str | None]],
    key: str | None,
) -> list[pd.DataFrame]:
    variables = _acs_var_set(year, dataset, geography)
    dfs = []
    seen_pairs: set[tuple[str | None, str | None]] = set()

    for state_fips, county_fips in pairs:
        pair = (state_fips, county_fips)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        try:
            df = _fetch_acs_state_county(
                year, dataset, geography, variables, state_fips, county_fips, key
            )
            if not df.empty:
                dfs.append(df)
        except Exception as e:
            warnings.warn(f"Census API error for state={state_fips} county={county_fips}: {e}")

    return dfs


def _fetch_decennial(
    geography: str,
    year: int,
    pairs: list[tuple[str | None, str | None]],
    key: str | None,
) -> list[pd.DataFrame]:
    """Fetch decennial census + supplementary ACS5 for 2010/2020."""
    dfs = []

    if year >= 2010:
        # 2010/2020: decennial provides a few vars; ACS5 provides the rest
        dec_vars_for_year = decennial_vars.loc[
            decennial_vars["year"] == year, "variable"
        ].tolist()
        acs_variables = _dec2010_acs_vars()
        sumfile = "sf1" if year == 2010 else "dhc"

        seen: set = set()
        for state_fips, county_fips in pairs:
            pair = (state_fips, county_fips)
            if pair in seen:
                continue
            seen.add(pair)

            try:
                df_dec = _fetch_decennial_state_county(
                    year, sumfile, geography, dec_vars_for_year, state_fips, county_fips, key
                )
                df_acs = _fetch_acs_state_county(
                    year, "acs5", geography, acs_variables, state_fips, county_fips, key
                )

                if df_dec.empty or df_acs.empty:
                    continue

                df_dec = _build_geoid(df_dec, geography)
                df_acs = _build_geoid(df_acs, geography)

                # merge on GEOID (semi-join: keep only GEOIDs in both)
                common = set(df_dec["GEOID"]) & set(df_acs["GEOID"])
                df_dec = df_dec[df_dec["GEOID"].isin(common)]
                df_acs = df_acs[df_acs["GEOID"].isin(common)]

                acs_extra_cols = [
                    c for c in df_acs.columns
                    if c not in ("GEOID", "NAME", "GEO_ID", "state", "county",
                                 "tract", "block group") and c not in df_dec.columns
                ]
                merged = df_dec.merge(
                    df_acs[["GEOID"] + acs_extra_cols], on="GEOID", how="left"
                )
                dfs.append(merged)

            except Exception as e:
                warnings.warn(f"Decennial API error for state={state_fips} county={county_fips}: {e}")

    else:
        # 1990/2000: multiple sumfiles
        sumfiles = decennial_vars.loc[
            decennial_vars["year"] == year, "sumfile"
        ].unique().tolist()

        seen: set = set()
        for state_fips, county_fips in pairs:
            pair = (state_fips, county_fips)
            if pair in seen:
                continue
            seen.add(pair)

            batch_dfs = []
            for sf in sumfiles:
                vars_for_sf = decennial_vars.loc[
                    (decennial_vars["year"] == year) & (decennial_vars["sumfile"] == sf),
                    "variable",
                ].tolist()
                if not vars_for_sf:
                    continue
                try:
                    df = _fetch_decennial_state_county(
                        year, sf, geography, vars_for_sf, state_fips, county_fips, key
                    )
                    if not df.empty:
                        df = _build_geoid(df, geography)
                        batch_dfs.append(df)
                except Exception as e:
                    warnings.warn(f"Decennial {year}/{sf} API error: {e}")

            if not batch_dfs:
                continue

            # Merge all sumfile dfs on GEOID
            merged = batch_dfs[0]
            for extra in batch_dfs[1:]:
                extra_cols = [
                    c for c in extra.columns
                    if c not in ("GEOID", "NAME", "GEO_ID", "state", "county", "tract") and c not in merged.columns
                ]
                merged = merged.merge(
                    extra[["GEOID"] + extra_cols], on="GEOID", how="outer"
                )

            dfs.append(merged)

    return dfs


def _sc_from_geoids(
    geoids: list[str],
    geography: str,
    year: int,
    dataset: str,
    key: str | None,
) -> tuple[list[str], None]:
    """Extract unique state FIPS from geoids; expand state GEOIDs to all counties if needed."""
    state_fips_set: set[str] = set()
    county_geoids_needed: list[str] = []  # state-only GEOIDs that need expansion

    for g in geoids:
        sf = g[:2]
        state_fips_set.add(sf)
        if len(g) == 2 and geography in ("tract", "block group"):
            county_geoids_needed.append(g)

    # For state-only geoids at sub-county geography, fetch county lists
    extra_fips: list[str] = []
    for sf in county_geoids_needed:
        cfips = _get_county_fips(year, dataset, sf, key)
        extra_fips.extend(cfips)

    return list(state_fips_set), None


def _filter_by_geoid(
    df: pd.DataFrame, geoid_patterns: list[str], geography: str
) -> pd.DataFrame:
    """Keep rows whose GEOID starts with any of the patterns (truncated to geo length)."""
    geo_lengths = {"state": 2, "county": 5, "tract": 11, "block group": 12, "zcta": 5}
    geo_len = geo_lengths.get(geography, None)

    def matches(g: str) -> bool:
        for pattern in geoid_patterns:
            p = pattern[:geo_len] if geo_len else pattern
            if g.startswith(p):
                return True
        return False

    mask = df["GEOID"].apply(matches)
    no_match = set(geoid_patterns) - set(
        p[:geo_len] if geo_len else p
        for p in geoid_patterns
        if any(g.startswith(p[:geo_len] if geo_len else p) for g in df["GEOID"])
    )
    if no_match:
        warnings.warn(f"The following GEOIDs had no match in census data: {no_match}")

    return df[mask]
