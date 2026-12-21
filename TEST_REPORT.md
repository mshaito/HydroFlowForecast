# Verification report

## Tested environment

Python 3.12.16, Streamlit 1.68.0, statsmodels 0.14.6, pandas 2.2.3, NumPy 2.3.5, Plotly 6.9.0, Folium 0.20.0, streamlit-folium 0.28.1, earthengine-api 1.7.57.

## Automated checks

`python -m pytest -q`: **11 passed** (one non-blocking dependency deprecation warning).

Tests cover daily coverage with a leap year, negative/missing values, CSV duplicate detection, GLDAS conversion and incomplete months, USGS series selection, the real bundled snapshot, ID and calendar checks, holdout leakage, date alignment through missing months, rolling folds, baseline, error metrics, export ZIP integrity, and the Streamlit offline example workflow.

## Live integration checks

- The USGS modern OGC daily endpoint returned 3,653 records for station 08057000 (Trinity River at Dallas, Texas), January 2015 to December 2024 inclusive. All 120 months had complete daily coverage.
- The monitoring-location radius query returned 100 nearest stream-type candidate stations (display limit) within 30 km of the Dallas reference point.
- Streamlit end-to-end: selected this USGS range, loaded data, fit Seasonal AR SARIMA, and received 12 future predictions and holdout results without app exceptions.
- NASA GLDAS settings screen and missing-Cloud-project error handling passed. Live authenticated retrieval was not run because no authorized Google Earth Engine project/credentials were available. The dataset ID, accumulation semantics, native resolution, and initialization route were verified against the official NASA/Google documentation.

## Limitations

This is a statistical hydrology workbench, not a validated operational forecast service. Predictions are site-specific, historically conditioned, and potentially inaccurate during extremes or under nonstationary forcing. See README for assumptions and source documentation.
