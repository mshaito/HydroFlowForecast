# HydroFlow Forecast v1.0.0

A standalone local Streamlit workbench for monthly river discharge and land surface runoff forecasting. It retrieves real hydrology data from the USGS or NASA GLDAS and also supports your own CSV. No forecast is fetched from an external model: the app estimates SARIMA locally.

## Quick start

Python 3.11 or 3.12 is recommended. Internet access is needed for API sources, Google Earth Engine, and map tiles. The bundled data and forecasting work offline.

1. Extract the ZIP and open a terminal in the `HydroFlowForecast` folder.
2. Create and activate a Python virtual environment:

   macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   Windows PowerShell:
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Install dependencies and launch:
   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

Open the local address displayed by Streamlit (usually http://localhost:8501).

### Try it without API credentials

Select **Upload CSV**, check **Use bundled real USGS example instead**, click **Load data**, then click **Run forecast**. The example is a verified archive of USGS station 08057000, Trinity River at Dallas, TX, for January 2015 through December 2024. It has 3,653 daily mean records and 120 complete calendar months. The snapshot and accession/source metadata are in `sample_data/`. It may differ from later USGS revisions. The separate synthetic monthly CSV exists only as an explicitly labeled testing fixture.

## Data sources and units

| Source | Input / selection | Monthly result | Access |
|---|---|---|---|
| USGS | Numeric station identifier, or map point and nearby USGS stream-location search | Arithmetic mean of valid daily mean discharge values (normally ft³/s, API units retained) | Public USGS OGC API v1; optional USGS API key |
| NASA GLDAS 2.1 | Land coordinate selected on map or entered manually | Monthly average daily surface runoff (mm/day water equivalent) for the native 0.25° grid cell | Google Earth Engine, registered Cloud project and local authentication |
| CSV | Date and numeric value columns, user-supplied units, daily or monthly | Daily average aggregated to monthly, or supplied monthly values | No API credentials |

### USGS data

- Uses the modern USGS Water Data API daily collection, parameter code **00060** (discharge), statistic **00003** (daily mean). The API is paginated.
- The nearby-station map uses the monitoring-locations collection and stream-type code ST, filters within the selected radius, and shows up to 100 nearest sites. This includes historical sites that may not have daily discharge available for the requested range.
- Start/end selectors include entire calendar months. By default a month needs at least 90% of its expected daily observations; change the coverage threshold in Data quality settings. Daily mean observations are averaged without inventing missing days.
- A station can have multiple time series. To avoid combining different instruments, the app selects the series with the most valid daily dates, reports the identifier, and retains approved status when resolving equal-date duplicates. Provisional records may change.
- Some signed tidal discharge records may be legitimate. Turn off the nonnegative option if applicable.
- Set the optional `USGS_API_KEY` environment variable or enter a key in API access. This key is not written to result archives. USGS API registrations and limits: https://api.waterdata.usgs.gov/docs/ogcapi/

### NASA GLDAS authentication (one-time)

NASA GES DISC GLDAS 2.1 uses the official Earth Engine dataset `NASA/GLDAS/V021/NOAH/G025/T3H` (Noah model, 0.25 degree, 3-hourly). Google Earth Engine access is required for this retrieval route.

1. Register at https://earthengine.google.com/ and create or select a Google Cloud project enabled and registered for Earth Engine use. See https://developers.google.com/earth-engine/guides/access.
2. In the activated environment, run:
   ```bash
   earthengine authenticate
   ```
   Alternatively, run `python -c "import ee; ee.Authenticate()"`.
3. Follow Google's authentication steps. In the app choose NASA GLDAS and paste your project ID (or set `EARTHENGINE_PROJECT` before launch).
4. Click a land point on the map, apply the selected coordinates, and choose historical dates from 2000 onwards. Click Load data. NASA data latency or masked grid cells can produce unavailable months. Try older dates or another land location.

**Runoff definition:** `Qs_acc` is backward 3-hour accumulated storm surface runoff in kg/m². For each full UTC calendar month, the app sums the 3-hour accumulations from 03:00 UTC on day 1 through 00:00 UTC on day 1 of the next month (inclusive), and divides by the number of calendar days. One kg/m² of water corresponds to one mm water-equivalent depth. The resulting unit is **mm/day**, not mm/month, not discharge in m³/s. All expected three-hour values must exist at the selected pixel. Missing/partial months are marked unusable. A land grid cell estimates runoff generation, not routed streamflow at a gauge. The app queries six-month chunks and uses the native projection. No NASA run has been live-verified without Earth Engine credentials; the aggregation rule is verified against NASA documentation and independently unit-tested.

### CSV format

Example of a daily input:

```csv
date,value
2020-01-01,251.4
2020-01-02,239.2
2020-01-03,231.0
```

Use the actual frequency and units. One record per day (or one per calendar month) is required; duplicate dates/months are rejected instead of double-counted. Use approximately 5 or more years of usable monthly observations. NaN, invalid numeric values, and negative values when nonnegative mode is on become missing; invalid dates are counted and excluded. CSV units are not converted automatically. For monthly files, the supplied averages are accepted as-is; day-level coverage is unknowable.

## Forecast and evaluation

- Calendar frequency is month start (MS) with annual seasonality of 12 months.
- Historical gaps are retained as missing rather than filled using future observations. The SARIMAX state-space likelihood handles missing observations.
- Automatic mode selects from SARIMA(1,0,0)(1,0,0,12), (0,0,1)(0,0,1,12), and (1,0,1)(1,0,0,12) using training-only AIC among converged fits, using standardized training observations and an intercept. A seasonally differenced manual alternative is available. Scaling is recalculated independently within each fit and reversed for predictions.
- A continuous chronological holdout is held aside for assessment. At least 36 observed training months are needed, plus the configured holdout. If the tail of a training window is missing, the model forecasts through that gap and aligns predictions to test months.
- After testing, the future model is separately fit to all available history, so the selected model can differ from the holdout fit.
- Optional rolling validation uses expanding chronological windows with non-overlapping test blocks; the candidate model is selected independently in each training window. Skipped folds and reasons are shown. This is not an independent external validation.
- The seasonal-naive baseline repeats the previous year, without looking at the actual held-out values. Paired metrics are calculated on common observed dates for fair comparison. An additional row reports all observed SARIMA test dates.
- Metrics: MAE, RMSE, signed bias (prediction minus actual), MAPE excluding actual zeros, Nash-Sutcliffe efficiency (undefined for constant observed values), and empirical prediction interval coverage. Missing observations are omitted. A negative NSE indicates poorer performance than predicting the observed mean.
- Nominal 80%, 90%, 95% or 99% prediction intervals use statsmodels conditional model forecasts. Nonnegative mode clips point estimates and bounds at zero. Actual coverage may be different, especially for skewed or extreme events. No transformation, watershed routing or climate forcing is applied.

Forecasts start one month after the last usable observed month; they are not necessarily from the present calendar date if the source ends earlier.

## Export

The **Data & export** tab creates a ZIP containing source observations, monthly coverage/QC, forecasts and intervals, holdout predictions and metrics, rolling results and fold status (if enabled), model candidate diagnostics, metadata including source and units, and standalone interactive HTML charts. No credentials are included.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The offline test suite checks calendar aggregation, missing records, duplicate dates, leap-year coverage, GLDAS accumulation units, USGS series selection, verified bundled sample, chronological isolation, future dates, rolling forecasts, metrics, ZIP integrity and the Streamlit offline workflow. The NASA authentication and live retrieval path requires your credentials and is not covered by the offline tests.

## References / documentation

- USGS. [Getting started with USGS Water Data OGC APIs](https://api.waterdata.usgs.gov/docs/ogcapi/).
- USGS. [Daily values schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/daily/schema?f=html).
- USGS. [Monitoring locations schema](https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/schema?f=html).
- USGS. [Trinity River at Dallas, TX, station 08057000](https://waterdata.usgs.gov/monitoring-location/08057000/).
- NASA GES DISC. [GLDAS Version 2 data README](https://docserver.gesdisc.eosdis.nasa.gov/public/project/hydrology/README_GLDAS2.pdf), especially sections 3.0 and 4.0, for accumulated variables and UTC interval alignment.
- Google Earth Engine. [NASA GLDAS-2.1 catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_GLDAS_V021_NOAH_G025_T3H).
- Google Earth Engine. [Authentication and initialization](https://developers.google.com/earth-engine/guides/auth).
- statsmodels. [SARIMAXResults.get_forecast](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAXResults.get_forecast.html).
- Streamlit. [Installation](https://docs.streamlit.io/get-started/installation).
- [streamlit-folium](https://github.com/randyzwitch/streamlit-folium).
- Hyndman & Athanasopoulos. [Forecasting: Principles and Practice (3rd ed.), time-series cross-validation](https://otexts.com/fpp3/tscv.html).

Use for research and education, not operational flood forecasting, emergency alerts, engineering design, or guaranteed future conditions.
