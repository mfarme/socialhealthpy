"""
sociome — Area Deprivation Index (ADI) and ADI-3 from US Census data.

Python port of the R sociome package by NikKrieger / Cleveland Clinic QHS.
"""

from .api import set_census_key, get_census_key
from .get_adi import get_adi
from .calculate_adi import calculate_adi
from .variables import acs_vars, decennial_vars, state_geoids

__all__ = [
    "get_adi",
    "calculate_adi",
    "set_census_key",
    "get_census_key",
    "acs_vars",
    "decennial_vars",
    "state_geoids",
]

__version__ = "0.1.0"
