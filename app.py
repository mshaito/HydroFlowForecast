"""HydroFlow Forecast: local Streamlit hydrology forecasting workbench."""
from __future__ import annotations
import hashlib
import io
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from hydro_data import (USGS_DOCS, GLDAS_DOCS, calendar_index, month_start, month_end,
                        nearby_stations, fetch_usgs_daily, fetch_gldas, parse_csv,
                        to_monthly, station_id)
from forecasting import (OPTIONS, AUTO, MIN_TRAIN, CANDIDATES, trim_series, fit_sarima, predict,
                         holdout_test, rolling_validation, seasonal_naive)
from visuals import forecast_figure, evaluation_figure, history_figure, export_zip

st.set_page_config(page_title="HydroFlow Forecast", page_icon="🌊", layout="wide")
st.markdown("""
<style>
.block-container {padding-top:2.1rem;max-width:1300px}
[data-testid="stMetric"] {background:#F2F7F9;border:1px solid #DDE9ED;padding:13px 16px;border-radius:10px}
[data-testid="stSidebar"] {border-right:1px solid #DCE9EC}
h1 {letter-spacing:-1.3px}
h2,h3 {letter-spacing:-.4px}
</style>
""", unsafe_allow_html=True)

SOURCES = ["USGS station discharge", "NASA GLDAS surface runoff", "Upload CSV"]
BASE = Path(__file__).resolve().parent
LAST_MONTH = (pd.Timestamp.today().to_period("M") - 1).to_timestamp()
SAMPLE = BASE / "sample_data" / "usgs_trinity_dallas_daily_2015_2024.csv"
SAMPLE_META = BASE / "sample_data" / "usgs_sample_metadata.json"

for key, value in {"data_bundle":None, "result_bundle":None, "latitude":32.7767,
                   "longitude":-96.7970, "station_input":"08057000", "stations":None,
                   "station_search":None}.items():
    if key not in st.session_state:
        st.session_state[key] = value

def set_location(lat, lon):
    st.session_state.latitude = round(float(lat), 5)
    st.session_state.longitude = round(float(lon), 5)

def set_station(value):
    st.session_state.station_input = str(value).removeprefix("USGS-")

def map_location(lat, lon, rows=None, source="usgs"):
    m = folium.Map(location=[lat, lon], zoom_start=7 if source=="usgs" else 4,
                   tiles="OpenStreetMap", control_scale=True)
    folium.Marker([lat,lon], tooltip="Selected search point" if source=="usgs" else "Selected GLDAS point",
                  icon=folium.Icon(color="darkblue",icon="map-marker",prefix="fa")).add_to(m)
    if rows is not None:
        for row in rows.itertuples():
            folium.CircleMarker([row.latitude,row.longitude],radius=5,color="#0B7992",
                fill=True,fill_opacity=.85,tooltip=f"{row.station} | {row.name} | {row.distance_km:.1f} km").add_to(m)
    return st_folium(m,height=350,use_container_width=True,key=f"location_map_{source}",
                     returned_objects=["last_clicked"])

def dates_ui(source_key, default_start, default_end, min_date=None, max_date=None):
    d1,d2=st.columns(2)
    kwargs={}
    if min_date is not None:
        kwargs["min_value"]=pd.Timestamp(min_date).date()
    if max_date is not None:
        kwargs["max_value"]=pd.Timestamp(max_date).date()
    a=d1.date_input("Start month",value=pd.Timestamp(default_start).date(),key=f"{source_key}_start",**kwargs)
    b=d2.date_input("End month",value=pd.Timestamp(default_end).date(),key=f"{source_key}_end",**kwargs)
    st.caption("The entire calendar month of each selected date is included.")
    return month_start(a),month_start(b)

def metric_table(df):
    show=df.rename(columns={"n":"Observed pairs","MAE":"MAE","RMSE":"RMSE","Bias":"Bias (pred − actual)",
                            "MAPE_pct":"MAPE (%)","NSE":"NSE","Interval_coverage_pct":"Interval coverage (%)"})
    st.dataframe(show,hide_index=True,width="stretch",
                 column_config={col:st.column_config.NumberColumn(format="%.3f")
                                for col in show.columns if col not in ("model","Observed pairs")})
    st.caption("MAE and RMSE are in the selected units; lower is better. Bias is prediction minus observation. NSE = 1 is perfect; 0 matches the observed mean. MAPE excludes actual zeros. Missing observations are not scored.")

with st.sidebar:
    st.title("HydroFlow")
    st.caption("MONTHLY HYDROLOGY FORECASTING")
    source=st.radio("Data source",SOURCES)
    st.divider()
    st.subheader("Forecast settings")
    horizon=st.slider("Future months",1,36,12)
    confidence=st.selectbox("Prediction interval",[.80,.90,.95,.99],index=2,format_func=lambda x:f"{x:.0%}")
    choice=st.selectbox("SARIMA specification",OPTIONS,
        help="Automatic compares three pre-specified seasonal models by training-only AIC. All use 12-month seasonality.")
    with st.expander("Evaluation settings",expanded=True):
        holdout=st.slider("Holdout months",3,24,12,
                         help="Most recent calendar months held aside before training.")
        use_rolling=st.checkbox("Advanced rolling validation",value=False)
        if use_rolling:
            rolling_horizon=st.slider("Months per rolling forecast",1,12,3)
            rolling_folds=st.slider("Maximum expanding-window folds",2,12,4)
        else:
            rolling_horizon,rolling_folds=3,4
    with st.expander("Data quality settings"):
        coverage=st.slider("Minimum daily coverage per month (%)",50,100,90,5)/100
        nonnegative=st.checkbox("Require nonnegative values and forecasts",value=True,
            help="Negative input values become missing and predicted values/bands are clipped at zero. Turn off for signed tidal discharge or signed CSV values.")
    st.divider()
    st.caption("Source documentation")
    st.markdown(f"[USGS Water Data API]({USGS_DOCS})\n\n[NASA GLDAS catalog]({GLDAS_DOCS})\n\n[SARIMAX documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.statespace.sarimax.SARIMAX.html)")

st.title("River flow & surface runoff forecasting")
st.markdown("Explore historical hydrology, generate seasonal forecasts, and assess out-of-sample accuracy.")
with st.expander("How to use this app",expanded=False):
    st.markdown("""
1. Select a data source and choose a station, land grid cell or CSV.
2. Select calendar months, then **Load data**. Review coverage and the last usable observation.
3. Select the forecast horizon and holdout settings in the sidebar. Click **Run forecast**.
4. Review the prediction interval, holdout and optional rolling validation. Export all results in a ZIP.

Use at least 4 years of usable monthly history for the default 12-month holdout; 5 or more years is preferable.
Forecasts are statistical extrapolations, not real-time flood warnings or physically routed hydrological predictions.
""")

st.header("1. Select and load data")
raw_csv=None
valid_input=True
meta_base={}
if source==SOURCES[0]:
    st.markdown("**USGS daily mean river discharge** · parameter 00060, statistic 00003")
    with st.expander("API access",expanded=False):
        st.caption("The public API can be rate limited. An API key is optional; it is never included in exports.")
        api_key=st.text_input("USGS API key",value=os.getenv("USGS_API_KEY",""),type="password",
                             key="usgs_key")
        st.markdown("[Request an API key](https://api.waterdata.usgs.gov/signup/)")
    left,right=st.columns([1,1])
    with left:
        st.text_input("USGS station number",key="station_input",
                      help="Enter a known station identifier (e.g. 08057000, Trinity River at Dallas, TX).")
        st.markdown("[Look up stations on USGS Water Data](https://waterdata.usgs.gov/)")
        st.markdown("**Find nearby stream stations**")
        c1,c2=st.columns(2)
        lat=c1.number_input("Latitude",min_value=-90.0,max_value=90.0,format="%.5f",key="latitude")
        lon=c2.number_input("Longitude",min_value=-180.0,max_value=180.0,format="%.5f",key="longitude")
        radius=st.slider("Search radius (km)",10,200,50,10)
        if st.button("Find nearby USGS stations",width="stretch"):
            try:
                with st.spinner("Searching USGS monitoring locations…"):
                    st.session_state.stations=nearby_stations(lat,lon,radius,api_key)
                    st.session_state.station_search=(lat,lon,radius)
            except Exception as exc:
                st.session_state.stations=None
                st.error(str(exc))
        rows=st.session_state.stations if st.session_state.station_search==(lat,lon,radius) else None
        if rows is not None:
            if rows.empty:
                st.info("No USGS stream stations within this radius. Expand the radius or move the search point.")
            else:
                labels={r.station:f"{r.station} | {r.name} ({r.distance_km:.1f} km)" for r in rows.itertuples()}
                chosen=st.selectbox("Nearby station candidates",list(labels),format_func=labels.get)
                st.button("Use selected station",on_click=set_station,args=(chosen,),width="stretch")
                st.caption("Stream-type locations are not guaranteed to have discharge observations for your dates.")
    with right:
        clicked=map_location(lat,lon,rows,source="usgs").get("last_clicked")
        if clicked:
            st.button(f"Use clicked location ({clicked['lat']:.3f}, {clicked['lng']:.3f})",
                      on_click=set_location,args=(clicked["lat"],clicked["lng"]),key="use_usgs_map")
        else:
            st.caption("Click the map, then use the clicked location to search nearby stations.")
    a,b=dates_ui("usgs","2010-01-01",LAST_MONTH,"1900-01-01",LAST_MONTH+pd.offsets.MonthEnd(0))
    selection={"source":source,"station":st.session_state.station_input.strip(),"start":str(a.date()),
               "end":str(b.date()),"coverage":coverage,"nonnegative":nonnegative}
    frequency="daily"

elif source==SOURCES[1]:
    st.markdown("**NASA GLDAS-2.1 Noah, 0.25° land grid** · surface runoff (Qs_acc)")
    st.info("NASA data are accessed through Google Earth Engine. Select a land location; this is grid-cell surface runoff depth, not measured river discharge.")
    left,right=st.columns([1,1])
    with left:
        st.markdown("**Credentials and location**")
        project=st.text_input("Earth Engine Cloud project ID",value=os.getenv("EARTHENGINE_PROJECT",""),
                              placeholder="my-earth-engine-project")
        with st.expander("One-time Earth Engine setup"):
            st.markdown("Register an Earth Engine-enabled Google Cloud project. On the computer running this app, authenticate once in a terminal:")
            st.code("earthengine authenticate",language="bash")
            st.markdown("[Authentication & initialization guide](https://developers.google.com/earth-engine/guides/auth)")
        c1,c2=st.columns(2)
        lat=c1.number_input("Latitude",min_value=-90.0,max_value=90.0,format="%.5f",key="latitude")
        lon=c2.number_input("Longitude",min_value=-180.0,max_value=180.0,format="%.5f",key="longitude")
        st.caption("Choose land between 60°S and 90°N. Ocean and masked cells return no data.")
    with right:
        clicked=map_location(lat,lon,source="gldas").get("last_clicked")
        if clicked:
            st.button(f"Use clicked location ({clicked['lat']:.3f}, {clicked['lng']:.3f})",
                      on_click=set_location,args=(clicked["lat"],clicked["lng"]),key="use_gldas_map")
        else:
            st.caption("Click a land point, then apply the clicked coordinates.")
    default_end=max(pd.Timestamp("2000-01-01"), LAST_MONTH-pd.DateOffset(months=4))
    a,b=dates_ui("gldas","2010-01-01",default_end,"2000-01-01",LAST_MONTH+pd.offsets.MonthEnd(0))
    st.caption("GLDAS archive releases can lag. Incomplete 3-hour coverage produces missing months. Long queries may take several minutes.")
    selection={"source":source,"latitude":lat,"longitude":lon,"start":str(a.date()),"end":str(b.date()),
               "nonnegative":nonnegative}
    frequency="monthly"

else:
    st.markdown("**Upload an existing daily or monthly hydrology series.**")
    st.caption("CSV must contain a date column and a numeric value column, with one record per day or month. Use ISO dates (YYYY-MM-DD).")
    file=st.file_uploader("CSV file",type=["csv"])
    try_sample=st.checkbox("Use bundled real USGS example instead (offline snapshot)",value=False)
    if try_sample:
        st.info("Archived USGS daily mean discharge, Trinity River at Dallas, TX (station 08057000), January 2015 to December 2024.")
    if file is None and not try_sample:
        st.download_button("Download example CSV",SAMPLE.read_bytes(),file_name=SAMPLE.name,mime="text/csv")
        st.info("Upload a CSV or choose the bundled USGS example to explore the app without API credentials.")
        valid_input=False
    else:
        try:
            payload=SAMPLE.read_bytes() if try_sample else file.getvalue()
            fingerprint=hashlib.sha256(payload).hexdigest()[:16]
            raw_csv=pd.read_csv(io.BytesIO(payload))
            if len(raw_csv.columns)<2 or raw_csv.empty:
                raise ValueError("CSV must have at least two columns and one data row.")
            cols=list(raw_csv.columns)
            date_guess=next((i for i,c in enumerate(cols) if "date" in c.lower() or "time" in c.lower()),0)
            value_guess=next((i for i,c in enumerate(cols) if c.lower() in ["value","streamflow","runoff","discharge"]),1)
            c1,c2,c3=st.columns(3)
            date_col=c1.selectbox("Date column",cols,index=date_guess,key=f"date_{fingerprint}",disabled=try_sample)
            value_col=c2.selectbox("Value column",cols,index=value_guess,key=f"val_{fingerprint}",disabled=try_sample)
            frequency=c3.selectbox("Input frequency",["daily","monthly"],index=0,
                                   key=f"freq_{fingerprint}",disabled=try_sample)
            unit=st.text_input("Units (as supplied)",value="ft³/s" if try_sample else "",
                               placeholder="e.g. m³/s, ft³/s, mm/day",key=f"unit_{fingerprint}",disabled=try_sample).strip()
            parsed,csv_qc=parse_csv(raw_csv,date_col,value_col,frequency)
            min_month,max_month=month_start(parsed.date.min()),month_start(parsed.date.max())
            a,b=dates_ui(f"csv_{fingerprint}_{date_col}",min_month,max_month,min_month,month_end(max_month))
            selection={"source":source,"file_sha256_prefix":fingerprint,"filename":SAMPLE.name if try_sample else file.name,
                       "date_column":date_col,"value_column":value_col,"frequency":frequency,"unit":unit or "CSV value units",
                       "start":str(a.date()),"end":str(b.date()),"coverage":coverage if frequency=="daily" else None,
                       "nonnegative":nonnegative,"bundled_usgs_snapshot":try_sample}
            meta_base={"source":"Archived USGS Trinity River daily discharge" if try_sample else "User-provided CSV",
                       "unit":unit or "CSV value units","filename":selection["filename"],
                       "aggregation":"Mean of available daily values" if frequency=="daily" else "One supplied value per calendar month",
                       **csv_qc}
            if try_sample:
                archived=json.loads(SAMPLE_META.read_text())
                meta_base.update({"source_url":archived["source_url"],"station":archived["station"],
                                  "parameter_code":archived["parameter_code"],"statistic_id":archived["statistic_id"],
                                  "archive_retrieved_at_utc":archived["retrieved_at_utc"],
                                  "selected_time_series":archived["selected_time_series"],
                                  "archive_note":archived["note"]})
            with st.expander("CSV preview"):
                st.dataframe(raw_csv.head(10),hide_index=True,width="stretch")
        except Exception as exc:
            st.error(f"CSV could not be prepared: {exc}")
            valid_input=False

if valid_input:
    try:
        months=calendar_index(a,b)
        if len(months)>600:
            raise ValueError("Select at most 50 years per request to keep data retrieval and validation manageable.")
        if len(months)<MIN_TRAIN+holdout:
            st.warning(f"Current range has only {len(months)} calendar months. Forecasting with a {holdout}-month holdout needs at least {MIN_TRAIN+holdout} months with sufficient observations.")
    except ValueError as exc:
        st.error(str(exc))
        valid_input=False
if st.button("Load data",type="primary",disabled=not valid_input,width="stretch"):
    try:
        with st.spinner("Retrieving and checking monthly data…"):
            if source==SOURCES[0]:
                raw,meta=fetch_usgs_daily(selection["station"],a,b,api_key)
            elif source==SOURCES[1]:
                bar=st.progress(0,text="Retrieving GLDAS in six-month batches")
                try:
                    raw,meta=fetch_gldas(lat,lon,a,b,project,progress=lambda x:bar.progress(x))
                finally:
                    bar.empty()
            else:
                raw,meta=parsed,meta_base
            qc,qc_meta=to_monthly(raw,a,b,frequency,coverage,nonnegative)
            meta.update(qc_meta)
            meta.update({"requested_start":str(a.date()),"requested_end":str(month_end(b).date()),
                         "retrieved_at_utc":datetime.now(timezone.utc).isoformat(),
                         "source_selection":selection})
            st.session_state.data_bundle={"selection":selection,"raw":raw,"qc":qc,"meta":meta}
            st.session_state.result_bundle=None
        st.success("Data loaded and monthly coverage calculated.")
    except Exception as exc:
        st.error(f"Data loading failed: {exc}")

bundle=st.session_state.data_bundle
if bundle is None:
    st.stop()
if not valid_input or bundle["selection"]!=selection:
    st.warning("The current data controls differ from the loaded series. Click Load data to apply the changes.")
    st.stop()

raw,qc,meta=bundle["raw"],bundle["qc"],bundle["meta"]
y=trim_series(qc.value)
unit=meta["unit"]
st.divider()
st.header("2. Review observations")
st.caption(f"{meta['source']} · {unit} · loaded {meta['retrieved_at_utc'][:10]} UTC")
m1,m2,m3,m4=st.columns(4)
m1.metric("Usable months",str(int(qc.value.notna().sum())))
m2.metric("Missing / excluded",str(int(qc.value.isna().sum())))
m3.metric("First usable",y.index[0].strftime("%b %Y"))
m4.metric("Last usable",y.index[-1].strftime("%b %Y"))
if meta.get("nonapproved_daily_records",0):
    st.caption(f"USGS records not explicitly marked approved: {meta['nonapproved_daily_records']}; provisional values may change.")
if meta.get("available_time_series",0)>1:
    st.warning(f"Multiple USGS time series found; the series with most valid dates was selected ({meta['selected_time_series']}).")
if meta.get("negative_records",0):
    st.caption(f"Input had {meta['negative_records']} negative values; " + ("excluded." if nonnegative else "retained."))
if qc.value.isna().any():
    st.caption("Months with insufficient observations are excluded. Internal gaps remain missing and are handled by the state-space model, without interpolation.")
if y.index[-1] != qc.index[-1]:
    st.warning("The latest requested months are unavailable or excluded. Forecasts begin immediately after the last usable observation, not the end of the requested range.")
st.plotly_chart(history_figure(qc,unit),width="stretch",key="history")
settings={"forecast_months":horizon,"holdout_months":holdout,"confidence":confidence,
          "model_choice":choice,"nonnegative":nonnegative,"rolling_enabled":use_rolling,
          "rolling_horizon":rolling_horizon,"rolling_folds":rolling_folds}
st.header("3. Fit and evaluate")
eligible=len(y)>holdout and int(y.iloc[:-holdout].notna().sum())>=MIN_TRAIN
if not eligible:
    st.warning(f"Need at least {MIN_TRAIN} usable training months before the {holdout}-month holdout. Extend the date range, reduce holdout, or choose a better-covered series.")
if st.button("Run forecast",type="primary",disabled=not eligible,width="stretch"):
    try:
        with st.status("Fitting SARIMA and evaluating forecasts…",expanded=True) as status:
            st.write("Holding out the latest months for independent testing.")
            test,metrics,train_fit=holdout_test(y,holdout,choice,confidence,nonnegative)
            rolling=rolling_metrics=rolling_status=pd.DataFrame()
            if use_rolling:
                st.write("Running expanding-window forecasts. Each fold uses only observations before its test window.")
                bar=st.progress(0)
                rolling,rolling_metrics,rolling_status=rolling_validation(y,rolling_horizon,rolling_folds,
                    choice,confidence,nonnegative,progress=lambda x:bar.progress(x))
                bar.empty()
            st.write("Refitting on all available history for the actual future forecast.")
            full_fit=fit_sarima(y,choice)
            future=predict(full_fit,horizon,confidence,nonnegative)
            future["seasonal_naive"]=seasonal_naive(y,future.index)
            st.session_state.result_bundle={"settings":settings,"future":future,"test":test,"metrics":metrics,
                "rolling":rolling,"rolling_metrics":rolling_metrics,"rolling_status":rolling_status,
                "full_model":full_fit.model,"holdout_model":train_fit.model,"aic":full_fit.aic,
                "diagnostics":{"full":full_fit.diagnostics,"holdout":train_fit.diagnostics}}
            status.update(label="Forecast and evaluation completed",state="complete",expanded=False)
    except Exception as exc:
        st.error(f"Forecast could not be fitted: {exc}")
result=st.session_state.result_bundle
if result is None:
    st.stop()
if result["settings"]!=settings:
    st.warning("Forecast settings changed. Click Run forecast again to update these results.")
    st.stop()

future,test=result["future"],result["test"]
fig_future=forecast_figure(y,future,unit,confidence)
fig_test=evaluation_figure(test,unit,confidence)
tabs=st.tabs(["Forecast","Holdout evaluation","Rolling validation","Data & export"])
with tabs[0]:
    k1,k2,k3=st.columns(3)
    k1.metric("Next month forecast",f"{future.forecast.iloc[0]:,.2f} {unit}")
    k2.metric("Forecast through",future.index[-1].strftime("%b %Y"))
    k3.metric("Full-history model",result["full_model"])
    order,season=CANDIDATES[result["full_model"]]
    st.caption(f"SARIMA{order} × {season}. Prediction intervals are conditional on the fitted model and do not represent future climate scenarios.")
    st.plotly_chart(fig_future,width="stretch",key="future")
    if nonnegative:
        st.caption("Forecast and interval endpoints are clipped at zero for nonnegative hydrology; coverage can differ from the nominal level.")
    st.dataframe(future.rename(columns={"forecast":"Forecast","lower":"Lower","upper":"Upper","seasonal_naive":"Seasonal naive"}),
                 width="stretch")
with tabs[1]:
    st.subheader("Chronological holdout")
    st.caption(f"Model trained using months before {test.index[0]:%b %Y}. Test window: {test.index[0]:%b %Y} to {test.index[-1]:%b %Y}. Selected model: {result['holdout_model']}.")
    sar=result["metrics"].iloc[0]
    l1,l2,l3,l4=st.columns(4)
    l1.metric("MAE",f"{sar.MAE:,.2f}")
    l2.metric("RMSE",f"{sar.RMSE:,.2f}")
    l3.metric("NSE",f"{sar.NSE:.3f}")
    l4.metric("Scored months",str(int(sar.n)))
    st.plotly_chart(fig_test,width="stretch",key="holdout")
    metric_table(result["metrics"])
    with st.expander("Holdout predictions"):
        st.dataframe(test,width="stretch")
with tabs[2]:
    if not use_rolling:
        st.info("Enable Advanced rolling validation in the sidebar and rerun the forecast.")
    elif result["rolling"].empty:
        st.warning("No rolling folds completed. Increase data history or decrease fold count/horizon.")
        st.dataframe(result["rolling_status"],hide_index=True,width="stretch")
    else:
        st.subheader("Expanding-window validation")
        st.caption("Each non-overlapping test block follows its training window; model selection repeats within each fold. Pooled scores combine all observed test dates.")
        st.dataframe(result["rolling_status"],hide_index=True,width="stretch")
        metric_table(result["rolling_metrics"])
        st.plotly_chart(evaluation_figure(result["rolling"],unit,confidence,"Rolling forecasts vs observed"),
                        width="stretch",key="rolling")
        with st.expander("Rolling predictions by fold and lead month"):
            st.dataframe(result["rolling"],width="stretch")
with tabs[3]:
    st.subheader("Quality control")
    st.dataframe(qc,width="stretch")
    with st.expander("Model estimation diagnostics"):
        st.markdown("**Full-history fit**")
        st.dataframe(result["diagnostics"]["full"],hide_index=True,width="stretch")
        st.markdown("**Holdout training fit**")
        st.dataframe(result["diagnostics"]["holdout"],hide_index=True,width="stretch")
        st.caption("AIC values are calculated on standardized training data and are only compared within the same training window.")
    with st.expander("Source and run metadata"):
        st.json(meta)
    st.subheader("Export results")
    export_meta={**meta,**settings,"full_model":result["full_model"],"holdout_model":result["holdout_model"],
                 "full_order":CANDIDATES[result["full_model"]],"holdout_order":CANDIDATES[result["holdout_model"]],
                 "first_usable_month":str(y.index[0].date()),"last_usable_month":str(y.index[-1].date()),
                 "interval_note":"Nominal, conditional SARIMA prediction intervals; clipped if nonnegative is enabled.",
                 "run_timestamp_utc":datetime.now(timezone.utc).isoformat(), "app_version":"1.0.0"}
    figs={"forecast_chart":fig_future,"holdout_chart":fig_test}
    if use_rolling and not result["rolling"].empty:
        figs["rolling_chart"]=evaluation_figure(result["rolling"],unit,confidence,"Rolling forecasts vs observed")
    archive=export_zip(raw,qc,future,test,result["metrics"],result["rolling"],result["rolling_metrics"],
                       result["rolling_status"],export_meta,result["diagnostics"],figs)
    st.download_button("Download results ZIP",archive,file_name="HydroFlow_results.zip",mime="application/zip",
                       type="primary",width="stretch")
    st.caption("Includes CSV data, monthly quality control, forecasts, evaluation metrics, model diagnostics, source metadata and standalone HTML charts.")

st.divider()
st.caption("Research and educational use. Verify forecasts against local hydrologic knowledge, especially during extreme events.")
