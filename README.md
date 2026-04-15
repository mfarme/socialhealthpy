# sociome (Python)

Python port of the R [`sociome`](https://github.com/ClevelandClinicQHS/sociome) package.

Operationalizes social determinants of health via Singh's **Area Deprivation Index (ADI)** and
the **Berg Indices (ADI-3)** using US Census / ACS data.

## Install

```bash
pip install sociome
```

Set your Census API key (get one at https://api.census.gov/data/key_signup.html):

```python
import sociome
sociome.set_census_key("YOUR_KEY")
# or env var: CENSUS_API_KEY
```

## Usage

```python
from sociome import get_adi

# ADI of all US states, 2019 ACS1
df = get_adi(geography="state", year=2019, dataset="acs1")

# ADI of Ohio counties, 2017 ACS5
df = get_adi(geography="county", state="OH", year=2017)

# ADI of CT counties, decennial 2010
df = get_adi(geography="county", state="CT", year=2010, dataset="decennial")

# With geometry (returns GeoDataFrame)
gdf = get_adi(geography="tract", state="OH", county="Cuyahoga", year=2019, geometry=True)

# Keep raw census indicators
df = get_adi(geography="state", year=2019, keep_indicators=True)

# Custom reference population via GEOIDs
df = get_adi(geography="tract", geoid=["10", "24015", "24029"], year=2019)

# Calculate ADI from raw census data you already have
from sociome import calculate_adi
raw = get_adi(geography="state", year=2019, raw_data_only=True)
result = calculate_adi(raw)

# Access factor loadings
print(result.attrs["loadings"])
```

## Outputs

Returns a `pandas.DataFrame` (or `geopandas.GeoDataFrame` when `geometry=True`) with:

| Column | Description |
|--------|-------------|
| `GEOID` | Census geographic identifier |
| `NAME` | Area name |
| `ADI` | Area Deprivation Index (mean=100, SD=20) |
| `Financial_Strength` | ADI-3 component |
| `Economic_Hardship_and_Inequality` | ADI-3 component |
| `Educational_Attainment` | ADI-3 component |

`NA` ADI = zero-household area (excluded from reference population).

Factor loadings stored in `df.attrs["loadings"]`.
