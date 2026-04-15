"""
Unit tests for sociome Python package.
Tests that don't require a Census API key (calculation logic only).
"""

import numpy as np
import pandas as pd
import pytest

from sociome.calculate_adi import calculate_adi, _factors_from_acs, _get_total_hh_colname
from sociome.variables import acs_vars, decennial_vars, state_geoids, resolve_state_fips


# ---------------------------------------------------------------------------
# variables.py tests
# ---------------------------------------------------------------------------

def test_acs_vars_shape():
    assert len(acs_vars) > 100
    assert "variable" in acs_vars.columns
    for col in ("set1", "set2", "set3", "dec2010"):
        assert col in acs_vars.columns


def test_decennial_vars_years():
    assert set(decennial_vars["year"].unique()) >= {1990, 2000, 2010, 2020}


def test_state_geoids_count():
    # 50 states + DC + PR = 52
    assert len(state_geoids) == 52


def test_resolve_state_fips_name():
    assert resolve_state_fips("Ohio") == "39"
    assert resolve_state_fips("ohio") == "39"


def test_resolve_state_fips_abbrev():
    assert resolve_state_fips("OH") == "39"
    assert resolve_state_fips("CA") == "06"


def test_resolve_state_fips_fips():
    assert resolve_state_fips("39") == "39"


def test_resolve_state_fips_invalid():
    with pytest.raises(ValueError):
        resolve_state_fips("XX")


# ---------------------------------------------------------------------------
# calculate_adi tests (using synthetic data)
# ---------------------------------------------------------------------------

def _make_acs_df(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Construct minimal synthetic ACS-like DataFrame for ADI calculation."""
    rng = np.random.default_rng(seed)

    def col(lo, hi):
        return rng.integers(lo, hi, size=n).astype(float)

    data = {
        "GEOID": [str(i).zfill(2) for i in range(n)],
        "NAME": [f"Area {i}" for i in range(n)],
        "B11005_001": col(500, 5000),  # total households
        "B11005_002": col(100, 2000),
        "B11005_005": col(10, 500),
        "B17010_001": col(200, 2000),
        "B17010_002": col(10, 400),
        "B19001_002": col(10, 200),
        "B19001_011": col(50, 500),
        "B19001_012": col(50, 500),
        "B19001_013": col(50, 500),
        "B19001_014": col(50, 500),
        "B19001_015": col(50, 500),
        "B19001_016": col(50, 500),
        "B19001_017": col(50, 500),
        "B19113_001": col(30000, 100000),  # median family income
        "B23025_003": col(500, 3000),
        "B23025_005": col(10, 200),
        "B25003_001": col(400, 4000),
        "B25003_002": col(200, 3000),
        "B25014_001": col(400, 4000),
        "B25014_005": col(0, 50),
        "B25014_006": col(0, 30),
        "B25014_007": col(0, 20),
        "B25014_011": col(0, 50),
        "B25014_012": col(0, 30),
        "B25014_013": col(0, 20),
        "B25044_001": col(400, 4000),
        "B25044_003": col(0, 100),
        "B25044_010": col(0, 100),
        "B25064_001": col(500, 2000),   # median rent
        "B25077_001": col(50000, 400000),  # median house value
        "B25088_002": col(500, 3000),   # median mortgage
        "B15003_001": col(300, 3000),
        "B15003_002": col(0, 50),
        "B15003_003": col(0, 30),
        "B15003_004": col(0, 30),
        "B15003_005": col(0, 30),
        "B15003_006": col(0, 30),
        "B15003_007": col(0, 30),
        "B15003_008": col(0, 30),
        "B15003_009": col(0, 30),
        "B15003_010": col(0, 30),
        "B15003_011": col(0, 30),
        "B15003_012": col(0, 30),
        "B15003_017": col(100, 500),
        "B15003_018": col(50, 300),
        "B15003_019": col(30, 200),
        "B15003_020": col(30, 200),
        "B15003_021": col(30, 200),
        "B15003_022": col(50, 400),
        "B15003_023": col(20, 200),
        "B15003_024": col(10, 100),
        "B15003_025": col(5, 50),
        "C17002_001": col(500, 5000),
        "C17002_002": col(10, 200),
        "C17002_003": col(20, 300),
        "C17002_004": col(20, 300),
        "C17002_005": col(20, 300),
        "C24010_001": col(200, 2000),
        "C24010_003": col(50, 500),
        "C24010_039": col(50, 500),
    }

    df = pd.DataFrame(data)
    # Ensure denominators > numerators
    df["B25003_002"] = np.minimum(df["B25003_002"], df["B25003_001"])
    df["B11005_005"] = np.minimum(df["B11005_005"], df["B11005_002"])
    df["B11005_002"] = np.minimum(df["B11005_002"], df["B11005_001"])
    return df


def test_get_total_hh_colname():
    df = _make_acs_df()
    assert _get_total_hh_colname(df) == "B11005_001"


def test_calculate_adi_basic():
    df = _make_acs_df(n=50)
    result = calculate_adi(df)

    assert "GEOID" in result.columns
    assert "NAME" in result.columns
    assert "ADI" in result.columns
    assert "Financial_Strength" in result.columns
    assert "Economic_Hardship_and_Inequality" in result.columns
    assert "Educational_Attainment" in result.columns
    assert len(result) == 50


def test_calculate_adi_standardized():
    df = _make_acs_df(n=50)
    result = calculate_adi(df)

    adi = result["ADI"].dropna()
    # mean ~100, SD ~20
    assert abs(adi.mean() - 100) < 5
    assert abs(adi.std() - 20) < 5


def test_calculate_adi_zero_hh():
    df = _make_acs_df(n=50)
    # Set first 5 rows to zero households
    df.loc[:4, "B11005_001"] = 0
    result = calculate_adi(df)

    assert result.loc[:4, "ADI"].isna().all()
    assert result.loc[5:, "ADI"].notna().all()


def test_calculate_adi_few_locations_warning():
    df = _make_acs_df(n=20)
    with pytest.warns(UserWarning, match="fewer than 30"):
        calculate_adi(df)


def test_calculate_adi_keep_indicators():
    df = _make_acs_df(n=50)
    result = calculate_adi(df, keep_indicators=True)

    indicator_cols = [
        "medianFamilyIncome", "medianMortgage", "medianRent",
        "pctFamiliesInPoverty", "pctOwnerOccupiedHousing",
    ]
    for col in indicator_cols:
        assert col in result.columns, f"Missing indicator: {col}"


def test_calculate_adi_loadings():
    df = _make_acs_df(n=50)
    result = calculate_adi(df)

    assert "loadings" in result.attrs
    loadings = result.attrs["loadings"]
    assert "ADI" in loadings
    assert "Financial_Strength" in loadings
    assert "loading" in loadings["ADI"].columns


def test_calculate_adi_missing_imputation():
    df = _make_acs_df(n=50)
    # Introduce some NaN in indicators
    result_df = df.copy()
    result_df.loc[10:15, "B19113_001"] = np.nan
    # Should not raise — imputation should handle it
    result = calculate_adi(result_df)
    assert len(result) == 50


def test_calculate_adi_invalid_input():
    with pytest.raises(TypeError):
        calculate_adi("not a dataframe")


def test_calculate_adi_missing_hh_col():
    df = _make_acs_df(n=50).drop(columns=["B11005_001"])
    with pytest.raises(ValueError, match="exactly one"):
        calculate_adi(df)
