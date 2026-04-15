"""
ADI & ADI-3 calculation — Python port of sociome::calculate_adi().

Uses sklearn PCA (1-component) to replicate psych::principal().
Standardizes to mean=100, SD=20, flips sign if needed.
Imputes missing via IterativeImputer (≈ mice pmm).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

# ---------------------------------------------------------------------------
# Expected signs of the 15 ADI indicators (positive = deprivation direction)
# ---------------------------------------------------------------------------

_ADI_SIGNS: dict[str, int] = {
    "medianFamilyIncome": -1,
    "medianMortgage": -1,
    "medianRent": -1,
    "medianHouseValue": -1,
    "pctFamiliesInPoverty": +1,
    "pctOwnerOccupiedHousing": -1,
    "ratioThoseMakingUnder10kToThoseMakingOver50k": +1,
    "pctPeopleLivingBelow150PctFederalPovertyLevel": +1,
    "pctHouseholdsWithChildrenThatAreSingleParent": +1,
    "pctHouseholdsWithNoVehicle": +1,
    "pctPeopleWithWhiteCollarJobs": -1,
    "pctPeopleUnemployed": +1,
    "pctPeopleWithAtLeastHSEducation": -1,
    "pctPeopleWithLessThan9thGradeEducation": +1,
    "pctHouseholdsWithOverOnePersonPerRoom": +1,
}

# ADI-3 component variable sets  (sign = contribution direction for that component)
_FINANCIAL_STRENGTH_SIGNS: dict[str, int] = {
    # income name resolved at runtime (medianFamilyIncome or medianHouseholdIncome)
    "medianMortgage": +1,
    "medianRent": +1,
    "medianHouseValue": +1,
    "pctPeopleWithWhiteCollarJobs": +1,
}

_ECONOMIC_HARDSHIP_SIGNS: dict[str, int] = {
    "pctFamiliesInPoverty": +1,
    "pctOwnerOccupiedHousing": -1,
    "ratioThoseMakingUnder10kToThoseMakingOver50k": +1,
    "pctPeopleLivingBelow150PctFederalPovertyLevel": +1,
    "pctHouseholdsWithChildrenThatAreSingleParent": +1,
    "pctHouseholdsWithNoVehicle": +1,
    "pctPeopleUnemployed": +1,
}

_EDUCATIONAL_ATTAINMENT_SIGNS: dict[str, int] = {
    "pctPeopleWithAtLeastHSEducation": +1,
    "pctPeopleWithLessThan9thGradeEducation": -1,
    "pctHouseholdsWithOverOnePersonPerRoom": -1,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TOTAL_HH_CANDIDATES = {"P018001", "P015001", "P0030001", "B11005_001", "P16_001N"}


def _get_total_hh_colname(df: pd.DataFrame) -> str:
    found = [c for c in df.columns if c in _TOTAL_HH_CANDIDATES]
    if len(found) != 1:
        raise ValueError(
            f"Data must have exactly one of {_TOTAL_HH_CANDIDATES}. "
            f"Found: {found}. Run get_adi() to obtain properly formatted data."
        )
    return found[0]


# ---------------------------------------------------------------------------
# Indicator calculation from raw census data
# ---------------------------------------------------------------------------

def _factors_from_acs(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    cols = set(d.columns)

    # Handle C24010_040 / C24010_039 renaming (pre/post 2010)
    if "C24010_040" in cols:
        if "C24010_039" in cols:
            warnings.warn(
                "Both C24010_039 and C24010_040 present. Using C24010_039.",
                stacklevel=4,
            )
        else:
            d = d.rename(columns={"C24010_040": "C24010_039"})

    # Median household income sub for 2015/2016 block group
    using_household_income = False
    if "B19013_001" in d.columns and "B19113_001" not in d.columns:
        warnings.warn(
            "Median household income (B19013_001) used in place of "
            "median family income (B19113_001). Expected for 2015/2016 block group data.",
            stacklevel=4,
        )
        d = d.rename(columns={"B19013_001": "B19113_001"})
        using_household_income = True

    median_income_name = "medianHouseholdIncome" if using_household_income else "medianFamilyIncome"

    # 2010/2020 decennial supplement — rename decennial cols to ACS equivalents
    if "B25003_001" not in d.columns:
        if "H003002" in d.columns:
            d = d.rename(columns={
                "H003002": "B25003_001",
                "H014002": "B25003_002",
                "P020002": "B11005_002",
                "P020008": "B11005_005",
            })
        elif "H3_002N" in d.columns:
            d = d.rename(columns={
                "H3_002N": "B25003_001",
                "H10_002N": "B25003_002",
            })
            d["B11005_005"] = d["P20_011N"] + d["P20_017N"]
            d["B11005_002"] = d["B11005_005"] + d["P20_003N"] + d["P20_006N"]

    # Unemployment from detailed age brackets if B23025_005 missing
    if "B23025_005" not in d.columns:
        unemployed_male = [
            "B23001_008", "B23001_015", "B23001_022", "B23001_029",
            "B23001_036", "B23001_043", "B23001_050", "B23001_057",
            "B23001_064", "B23001_071", "B23001_076", "B23001_081",
            "B23001_086",
        ]
        unemployed_female = [
            "B23001_094", "B23001_101", "B23001_108", "B23001_115",
            "B23001_122", "B23001_129", "B23001_136", "B23001_143",
            "B23001_150", "B23001_157", "B23001_162", "B23001_167",
            "B23001_172",
        ]
        labor_male = [
            "B23001_006", "B23001_013", "B23001_020", "B23001_027",
            "B23001_034", "B23001_041", "B23001_048", "B23001_055",
            "B23001_062", "B23001_069", "B23001_074", "B23001_079",
            "B23001_084",
        ]
        labor_female = [
            "B23001_092", "B23001_099", "B23001_106", "B23001_113",
            "B23001_120", "B23001_127", "B23001_134", "B23001_141",
            "B23001_148", "B23001_155", "B23001_160", "B23001_165",
            "B23001_170",
        ]

        def _sum_cols(df, cols):
            available = [c for c in cols if c in df.columns]
            return df[available].sum(axis=1)

        d["B23025_005"] = _sum_cols(d, unemployed_male) + _sum_cols(d, unemployed_female)
        d["B23025_003"] = _sum_cols(d, labor_male) + _sum_cols(d, labor_female)

    # Education — B15002 (sex-split) vs B15003 (combined)
    if "B15002_001" in d.columns:
        d["Nless9thgrade"] = (
            d.get("B15002_003", 0) + d.get("B15002_020", 0) +
            d.get("B15002_004", 0) + d.get("B15002_021", 0) +
            d.get("B15002_005", 0) + d.get("B15002_022", 0) +
            d.get("B15002_006", 0) + d.get("B15002_023", 0)
        )
        d["Nhighschoolup"] = (
            d.get("B15002_011", 0) + d.get("B15002_028", 0) +
            d.get("B15002_012", 0) + d.get("B15002_029", 0) +
            d.get("B15002_013", 0) + d.get("B15002_030", 0) +
            d.get("B15002_014", 0) + d.get("B15002_031", 0) +
            d.get("B15002_015", 0) + d.get("B15002_032", 0) +
            d.get("B15002_016", 0) + d.get("B15002_033", 0) +
            d.get("B15002_017", 0) + d.get("B15002_034", 0) +
            d.get("B15002_018", 0) + d.get("B15002_035", 0)
        )
        d["B15003_001"] = d["B15002_001"]
    else:
        d["Nless9thgrade"] = (
            d.get("B15003_002", 0) + d.get("B15003_003", 0) +
            d.get("B15003_004", 0) + d.get("B15003_005", 0) +
            d.get("B15003_006", 0) + d.get("B15003_007", 0) +
            d.get("B15003_008", 0) + d.get("B15003_009", 0) +
            d.get("B15003_010", 0) + d.get("B15003_011", 0) +
            d.get("B15003_012", 0)
        )
        d["Nhighschoolup"] = (
            d.get("B15003_017", 0) + d.get("B15003_018", 0) +
            d.get("B15003_019", 0) + d.get("B15003_020", 0) +
            d.get("B15003_021", 0) + d.get("B15003_022", 0) +
            d.get("B15003_023", 0) + d.get("B15003_024", 0) +
            d.get("B15003_025", 0)
        )

    # Compute indicators
    income_lt10 = d.get("B19001_002", np.nan)
    income_gt50 = (
        d.get("B19001_011", 0) + d.get("B19001_012", 0) + d.get("B19001_013", 0) +
        d.get("B19001_014", 0) + d.get("B19001_015", 0) + d.get("B19001_016", 0) +
        d.get("B19001_017", 0)
    )

    crowded = (
        d.get("B25014_005", 0) + d.get("B25014_006", 0) + d.get("B25014_007", 0) +
        d.get("B25014_011", 0) + d.get("B25014_012", 0) + d.get("B25014_013", 0)
    )

    less150 = (
        d.get("C17002_002", 0) + d.get("C17002_003", 0) +
        d.get("C17002_004", 0) + d.get("C17002_005", 0)
    )

    indicators = pd.DataFrame({
        median_income_name: d["B19113_001"],
        "medianMortgage": d.get("B25088_002", np.nan),
        "medianRent": d.get("B25064_001", np.nan),
        "medianHouseValue": d.get("B25077_001", np.nan),
        "pctFamiliesInPoverty": d["B17010_002"] / d["B17010_001"],
        "pctOwnerOccupiedHousing": d["B25003_002"] / d["B25003_001"],
        "ratioThoseMakingUnder10kToThoseMakingOver50k": np.log(100 * income_lt10 / income_gt50),
        "pctPeopleLivingBelow150PctFederalPovertyLevel": less150 / d["C17002_001"],
        "pctHouseholdsWithChildrenThatAreSingleParent": d["B11005_005"] / d["B11005_002"],
        "pctHouseholdsWithNoVehicle": (d.get("B25044_003", 0) + d.get("B25044_010", 0)) / d["B25044_001"],
        "pctPeopleWithWhiteCollarJobs": (d.get("C24010_003", 0) + d.get("C24010_039", 0)) / d["C24010_001"],
        "pctPeopleUnemployed": d["B23025_005"] / d["B23025_003"],
        "pctPeopleWithAtLeastHSEducation": d["Nhighschoolup"] / d["B15003_001"],
        "pctPeopleWithLessThan9thGradeEducation": d["Nless9thgrade"] / d["B15003_001"],
        "pctHouseholdsWithOverOnePersonPerRoom": crowded / d["B25014_001"],
    })

    # Replace inf/nan
    indicators = indicators.replace([np.inf, -np.inf], np.nan)
    return indicators


def _factors_from_2000_decennial(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    income_lt10 = d.get("P052002", np.nan)
    income_gt50 = (
        d.get("P052011", 0) + d.get("P052012", 0) + d.get("P052013", 0) +
        d.get("P052014", 0) + d.get("P052015", 0) + d.get("P052016", 0) +
        d.get("P052017", 0)
    )

    less150 = (
        d.get("P088002", 0) + d.get("P088003", 0) + d.get("P088004", 0) +
        d.get("P088005", 0) + d.get("P088006", 0)
    )

    Nhighschoolup = (
        d.get("P037011", 0) + d.get("P037028", 0) + d.get("P037012", 0) +
        d.get("P037029", 0) + d.get("P037013", 0) + d.get("P037030", 0) +
        d.get("P037014", 0) + d.get("P037031", 0) + d.get("P037015", 0) +
        d.get("P037032", 0) + d.get("P037016", 0) + d.get("P037033", 0) +
        d.get("P037017", 0) + d.get("P037034", 0) + d.get("P037018", 0) +
        d.get("P037035", 0)
    )

    Nless9thgrade = (
        d.get("P037003", 0) + d.get("P037020", 0) + d.get("P037004", 0) +
        d.get("P037021", 0) + d.get("P037005", 0) + d.get("P037022", 0) +
        d.get("P037006", 0) + d.get("P037023", 0)
    )

    crowded = (
        d.get("H020005", 0) + d.get("H020006", 0) + d.get("H020007", 0) +
        d.get("H020011", 0) + d.get("H020012", 0) + d.get("H020013", 0)
    )

    indicators = pd.DataFrame({
        "medianFamilyIncome": d["P077001"],
        "medianMortgage": d.get("H091001", np.nan),
        "medianRent": d.get("H063001", np.nan),
        "medianHouseValue": d.get("H085001", np.nan),
        "pctFamiliesInPoverty": d["P090002"] / d["P090001"],
        "pctOwnerOccupiedHousing": d["H004002"] / d["H004001"],
        "ratioThoseMakingUnder10kToThoseMakingOver50k": np.log(100 * income_lt10 / income_gt50),
        "pctPeopleLivingBelow150PctFederalPovertyLevel": less150 / d["P088001"],
        "pctHouseholdsWithChildrenThatAreSingleParent": d["P019005"] / d["P019002"],
        "pctHouseholdsWithNoVehicle": (d.get("H044003", 0) + d.get("H044010", 0)) / d["H044001"],
        "pctPeopleWithWhiteCollarJobs": (d.get("P050003", 0) + d.get("P050050", 0)) / d["P050001"],
        "pctPeopleUnemployed": (d.get("P043007", 0) + d.get("P043014", 0)) / (d.get("P043005", 0) + d.get("P043012", 0)),
        "pctPeopleWithAtLeastHSEducation": Nhighschoolup / d["P037001"],
        "pctPeopleWithLessThan9thGradeEducation": Nless9thgrade / d["P037001"],
        "pctHouseholdsWithOverOnePersonPerRoom": crowded / d["H020001"],
    })

    indicators = indicators.replace([np.inf, -np.inf], np.nan)
    return indicators


def _factors_from_1990_decennial(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    family_poverty = sum(d.get(f"P123{str(i).zfill(4)}", 0) for i in range(13, 25))

    income_lt10 = d.get("P0800001", 0) + d.get("P0800002", 0)
    income_gt50 = sum(d.get(f"P0800{str(i).zfill(3)}", 0) for i in range(19, 26))

    less150 = sum(d.get(f"P121{str(i).zfill(4)}", 0) for i in range(1, 6))
    poverty_determined = less150 + sum(d.get(f"P121{str(i).zfill(4)}", 0) for i in range(6, 10))

    oneparent = d.get("P0180002", 0) + d.get("P0180003", 0)
    allchildren = oneparent + d.get("P0180001", 0) + d.get("P0180004", 0) + d.get("P0180005", 0)

    novehicle = d.get("H0410001", 0) + d.get("H0410003", 0)
    vehicles_total = novehicle + d.get("H0410002", 0) + d.get("H0410004", 0)

    whitecollar = d.get("P0780001", 0) + d.get("P0780002", 0)
    employed = d.get("P0700002", 0) + d.get("P0700006", 0)
    unemployed = d.get("P0700003", 0) + d.get("P0700007", 0)
    labor = employed + unemployed

    Nhsup = sum(d.get(f"P057{str(i).zfill(4)}", 0) for i in range(3, 8))
    people25 = Nhsup + d.get("P0570001", 0) + d.get("P0570002", 0)

    crowded = d.get("H0210003", 0) + d.get("H0210004", 0) + d.get("H0210005", 0)
    crowding_total = crowded + d.get("H0210001", 0) + d.get("H0210002", 0)

    indicators = pd.DataFrame({
        "medianFamilyIncome": d["P107A001"],
        "medianMortgage": d.get("H052A001", np.nan),
        "medianRent": d.get("H043A001", np.nan),
        "medianHouseValue": d.get("H023B001", np.nan),
        "pctFamiliesInPoverty": family_poverty / d["P0040001"],
        "pctOwnerOccupiedHousing": d["H0030001"] / d["H0020001"],
        "ratioThoseMakingUnder10kToThoseMakingOver50k": np.log(100 * income_lt10 / income_gt50),
        "pctPeopleLivingBelow150PctFederalPovertyLevel": less150 / poverty_determined,
        "pctHouseholdsWithChildrenThatAreSingleParent": oneparent / allchildren,
        "pctHouseholdsWithNoVehicle": novehicle / vehicles_total,
        "pctPeopleWithWhiteCollarJobs": whitecollar / employed,
        "pctPeopleUnemployed": unemployed / labor,
        "pctPeopleWithAtLeastHSEducation": Nhsup / people25,
        "pctPeopleWithLessThan9thGradeEducation": d["P0570001"] / people25,
        "pctHouseholdsWithOverOnePersonPerRoom": crowded / crowding_total,
    })

    indicators = indicators.replace([np.inf, -np.inf], np.nan)
    return indicators


def _calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    cols = set(df.columns)
    if "B17010_001" in cols:
        return _factors_from_acs(df)
    elif "P077001" in cols:
        return _factors_from_2000_decennial(df)
    elif "P107A001" in cols:
        return _factors_from_1990_decennial(df)
    else:
        raise ValueError("Data missing at least one variable necessary to calculate ADI.")


# ---------------------------------------------------------------------------
# PCA-based index calculation  (mirrors psych::principal + sign flip)
# ---------------------------------------------------------------------------

def _calc_index(
    expected_signs: dict[str, int],
    indicators_hh: pd.DataFrame,
    nonzero_mask: pd.Series,
    n_total: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    1-component PCA on selected indicators.
    Returns (scores_full_length, loadings_df).
    scores_full_length has NaN where nonzero_mask is False.
    """
    vars_needed = [v for v in expected_signs if v in indicators_hh.columns]
    X = indicators_hh[vars_needed].values.astype(float)

    pca = PCA(n_components=1)
    scores = pca.fit_transform(X).ravel()  # shape (n_hh,)

    # loadings = components_ (1 x p) transposed, scaled by sqrt(eigenvalue)
    raw_loadings = pca.components_[0] * np.sqrt(pca.explained_variance_[0])

    # Sign flip check: do loadings agree with expected signs?
    exp_signs_arr = np.array([expected_signs[v] for v in vars_needed])
    signage_flipper = np.sign(np.sum(np.sign(raw_loadings) * exp_signs_arr))
    if signage_flipper == 0:
        signage_flipper = 1.0

    scores = scores * signage_flipper

    # Standardise: mean=100, SD=20
    scores = (scores - scores.mean()) / scores.std(ddof=1) * 20 + 100

    # Fill into full-length array (NaN for zero-hh areas)
    result = np.full(n_total, np.nan)
    result[nonzero_mask.values] = scores

    loadings_df = pd.DataFrame({"factor": vars_needed, "loading": raw_loadings * signage_flipper})

    return result, loadings_df


# ---------------------------------------------------------------------------
# Public: calculate_adi
# ---------------------------------------------------------------------------

def calculate_adi(
    data_raw: pd.DataFrame,
    keep_indicators: bool = False,
) -> pd.DataFrame:
    """
    Calculate ADI and ADI-3 from raw census data.

    Parameters
    ----------
    data_raw : pd.DataFrame
        Wide DataFrame of census variables — output of get_adi(raw_data_only=True).
        Must contain GEOID, NAME, and all relevant census variable columns.
    keep_indicators : bool
        If True, retain the 15 computed indicator columns plus raw census columns.

    Returns
    -------
    pd.DataFrame with columns GEOID, NAME, ADI, Financial_Strength,
    Economic_Hardship_and_Inequality, Educational_Attainment.
    Factor loadings stored in df.attrs["loadings"] (dict of component -> DataFrame).
    """
    if not isinstance(data_raw, pd.DataFrame):
        raise TypeError("data_raw must be a pandas DataFrame")

    total_hh_col = _get_total_hh_colname(data_raw)

    nonzero_mask = data_raw[total_hh_col] != 0
    n_total = len(data_raw)

    indicators = _calculate_indicators(data_raw)

    indicators_hh = indicators[nonzero_mask].reset_index(drop=True)

    if len(indicators_hh) < 30:
        warnings.warn(
            f"Calculating ADI and ADI-3 from fewer than 30 locations ({len(indicators_hh)}). "
            "Recommend adding more for trustworthy results."
        )

    # Impute missing
    if indicators_hh.isnull().any().any():
        try:
            imp = IterativeImputer(max_iter=50, random_state=0)
            imputed = imp.fit_transform(indicators_hh.values)
            indicators_hh = pd.DataFrame(
                imputed, columns=indicators_hh.columns
            )
            print("Single imputation performed.")
        except Exception as e:
            raise RuntimeError(
                f"Imputation unsuccessful. Neither ADIs nor ADI-3s were calculated.\n{e}"
            ) from e

    # Resolve income column name (may be medianHouseholdIncome)
    income_col = indicators_hh.columns[0]  # always first column

    adi_signs = {income_col if k == "medianFamilyIncome" else k: v
                 for k, v in _ADI_SIGNS.items()
                 if k == "medianFamilyIncome" or k in indicators_hh.columns}
    # make sure income col is in adi_signs
    if income_col not in adi_signs:
        adi_signs[income_col] = -1

    fin_signs = {income_col: +1, **{k: v for k, v in _FINANCIAL_STRENGTH_SIGNS.items() if k in indicators_hh.columns}}

    # Compute four indices
    adi_scores, adi_loadings = _calc_index(adi_signs, indicators_hh, nonzero_mask, n_total)
    fin_scores, fin_loadings = _calc_index(fin_signs, indicators_hh, nonzero_mask, n_total)
    econ_scores, econ_loadings = _calc_index(
        {k: v for k, v in _ECONOMIC_HARDSHIP_SIGNS.items() if k in indicators_hh.columns},
        indicators_hh, nonzero_mask, n_total
    )
    edu_scores, edu_loadings = _calc_index(
        {k: v for k, v in _EDUCATIONAL_ATTAINMENT_SIGNS.items() if k in indicators_hh.columns},
        indicators_hh, nonzero_mask, n_total
    )

    out = data_raw[["GEOID", "NAME"]].copy()
    out["ADI"] = adi_scores
    out["Financial_Strength"] = fin_scores
    out["Economic_Hardship_and_Inequality"] = econ_scores
    out["Educational_Attainment"] = edu_scores

    if keep_indicators:
        # Re-index indicators to match full data_raw index
        indicators_full = pd.DataFrame(np.nan, index=data_raw.index, columns=indicators.columns)
        indicators_full[nonzero_mask] = indicators[nonzero_mask].values
        out = pd.concat([out, indicators_full, data_raw.drop(columns=["GEOID", "NAME"])], axis=1)

    out.attrs["loadings"] = {
        "ADI": adi_loadings,
        "Financial_Strength": fin_loadings,
        "Economic_Hardship_and_Inequality": econ_loadings,
        "Educational_Attainment": edu_loadings,
    }

    return out
