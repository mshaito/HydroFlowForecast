"""Hydrology data access and calendar-month quality control."""
from __future__ import annotations

import math
from datetime import date
from urllib.parse import urljoin, urlparse
import re

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USGS_API = "https://api.waterdata.usgs.gov/ogcapi/v1/collections"
USGS_DOCS = "https://api.waterdata.usgs.gov/docs/ogcapi/"
GLDAS_COLLECTION = "NASA/GLDAS/V021/NOAH/G025/T3H"
GLDAS_DOCS = "https://developers.google.com/earth-engine/datasets/catalog/NASA_GLDAS_V021_NOAH_G025_T3H"


def month_start(value):
    return pd.Timestamp(value).to_period("M").to_timestamp()


def month_end(value):
    return month_start(value) + pd.offsets.MonthEnd(0)


def calendar_index(start, end):
    a, b = month_start(start), month_start(end)
    if a > b:
        raise ValueError("Start month must precede or equal end month.")
    return pd.date_range(a, b, freq="MS", name="month")


def request_session():
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.6,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=["GET"], respect_retry_after_header=False)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.headers.update({"Accept": "application/geo+json, application/json",
                      "User-Agent": "HydroFlowForecast/1.0"})
    return s


def usgs_features(collection, params, api_key="", page_limit=100):
    """Follow API continuation links. Never return a silently truncated result."""
    url = f"{USGS_API}/{collection}/items"
    params = dict(params, f="json", limit=1000)
    rows, seen = [], set()
    with request_session() as s:
        for _ in range(page_limit):
            query = dict(params)
            if api_key:
                query["api_key"] = api_key
            try:
                response = s.get(url, params=query, timeout=(12, 60))
                if response.status_code == 429:
                    raise ValueError("USGS rate limit reached. Try later or provide your USGS API key.")
                if not response.ok:
                    raise ValueError(f"USGS API returned HTTP {response.status_code}. Check the station/date range and API status.")
                doc = response.json()
            except requests.RequestException:
                raise ValueError("Unable to reach USGS. Check internet access, then retry.") from None
            if "features" not in doc:
                raise ValueError("USGS returned an unexpected response, rather than GeoJSON features.")
            rows.extend(doc["features"])
            nxt = next((x.get("href") for x in doc.get("links", []) if x.get("rel") == "next"), None)
            if not nxt or not doc["features"]:
                return rows
            url = urljoin(url, nxt)
            if urlparse(url).hostname != "api.waterdata.usgs.gov" or urlparse(url).scheme != "https":
                raise ValueError("Unexpected USGS continuation URL.")
            if url in seen:
                raise ValueError("USGS returned a repeated continuation URL.")
            seen.add(url)
            params = {}
    raise ValueError("USGS query exceeds the pagination limit. Reduce the date range or search radius.")


def station_id(value):
    value = str(value).strip().upper()
    if not value.startswith("USGS-"):
        value = "USGS-" + value
    if not re.fullmatch(r"USGS-\d{4,15}", value):
        raise ValueError("Enter a numeric USGS station number, e.g., 08057000.")
    return value


def haversine_km(lat, lon, other_lat, other_lon):
    a, b = math.radians(lat), math.radians(other_lat)
    dlat, dlon = b-a, math.radians(other_lon-lon)
    h = math.sin(dlat/2)**2 + math.cos(a)*math.cos(b)*math.sin(dlon/2)**2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1, max(0, h))))


def nearby_stations(lat, lon, radius_km, api_key=""):
    """Find stream-type monitoring locations, not a guarantee of discharge records."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Invalid coordinates.")
    dy = radius_km / 110.5
    dx = min(180, radius_km / (111.0 * max(0.01, math.cos(math.radians(min(89.9, abs(lat)+dy))))))
    west, east = lon-dx, lon+dx
    if dx >= 180:
        ranges = [(-180, 180)]
    elif west < -180:
        ranges = [(west+360, 180), (-180, east)]
    elif east > 180:
        ranges = [(west, 180), (-180, east-360)]
    else:
        ranges = [(west, east)]
    result = {}
    for w, e in ranges:
        bbox = f"{w},{max(-90, lat-dy)},{e},{min(90, lat+dy)}"
        for feat in usgs_features("monitoring-locations",
                                  {"bbox": bbox, "site_type_code": "ST", "agency_code": "USGS"},
                                  api_key, page_limit=20):
            props = feat.get("properties", {})
            coords = (feat.get("geometry") or {}).get("coordinates")
            if not coords or not isinstance(coords[0], (int, float)):
                continue
            x, y = coords[:2]
            sid = props.get("id") or feat.get("id")
            if not sid:
                continue
            dist = haversine_km(lat, lon, y, x)
            if dist <= radius_km:
                result[sid] = {"station": sid, "name": props.get("monitoring_location_name") or props.get("name") or sid,
                               "latitude": y, "longitude": x, "distance_km": round(dist, 2)}
    return pd.DataFrame(sorted(result.values(), key=lambda k: k["distance_km"])[:100],
                        columns=["station", "name", "latitude", "longitude", "distance_km"])


def parse_usgs_daily(features):
    rows = []
    for f in features:
        p = f.get("properties", {})
        rows.append({"date": p.get("time"), "value": p.get("value"),
                     "series_id": p.get("time_series_id") or p.get("timeseries_id") or "unspecified",
                     "approval": p.get("approval_status", p.get("approvals_status", "")),
                     "modified": p.get("last_modified", ""),
                     "unit": p.get("unit_of_measure", "")})
    if not rows:
        raise ValueError("No daily mean discharge records found for this station and date range.")
    raw = pd.DataFrame(rows)
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw = raw.dropna(subset=["date"]).copy()
    if raw.empty:
        raise ValueError("USGS returned no valid dates.")
    # Retain a single physical time series rather than averaging different instruments.
    counts = raw.dropna(subset=["value"]).groupby("series_id")["date"].nunique()
    if counts.empty:
        raise ValueError("USGS returned no numeric discharge values.")
    selected = str(counts.sort_values(ascending=False, kind="stable").index[0])
    daily = raw.loc[raw.series_id == selected].copy()
    units = daily["unit"].dropna().astype(str).str.strip().unique()
    units = [u for u in units if u]
    if len(units) > 1:
        raise ValueError("USGS series has mixed units. Select another station.")
    daily["valid_value"] = daily["value"].notna()
    daily["approved"] = daily["approval"].astype(str).str.contains("Approved", case=False)
    daily = (daily.sort_values(["date", "valid_value", "approved", "modified"])
             .drop_duplicates("date", keep="last").sort_values("date"))
    return daily[["date", "value", "approval", "series_id", "unit"]].reset_index(drop=True), {
        "selected_time_series": selected, "available_time_series": int(len(counts)),
        "unit": units[0] if units else "ft³/s (USGS parameter 00060)",
        "nonapproved_daily_records": int((~daily["approved"]).sum())
    }


def fetch_usgs_daily(station, start, end, api_key=""):
    station = station_id(station)
    features = usgs_features("daily", {
        "monitoring_location_id": station, "parameter_code": "00060", "statistic_id": "00003",
        "time": f"{month_start(start).date()}/{month_end(end).date()}"
    }, api_key)
    daily, meta = parse_usgs_daily(features)
    meta.update({"source": "USGS daily mean streamflow", "station": station, "parameter_code": "00060",
                 "statistic_id": "00003", "source_url": USGS_DOCS, "aggregation": "Arithmetic mean of daily values"})
    return daily, meta


def gldas_monthly_values(rows):
    """Convert complete native-grid 3-hour totals to mm/day per calendar month."""
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise ValueError("No GLDAS months returned.")
    for col in ("runoff_sum", "valid_count", "expected_count"):
        raw[col] = pd.to_numeric(raw.get(col, pd.Series(np.nan, index=raw.index)), errors="coerce")
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["valid_count"] = raw["valid_count"].fillna(0)
    raw["coverage"] = raw["valid_count"] / raw["expected_count"]
    raw["value"] = raw["runoff_sum"] / (raw["expected_count"]/8)
    raw.loc[(raw["valid_count"] != raw["expected_count"]) | (raw["value"] < 0) |
            ~np.isfinite(raw["value"]), "value"] = np.nan
    return raw


def fetch_gldas(lat, lon, start, end, project, progress=None):
    """NASA 3-hour accumulation -> monthly mean daily water-equivalent depth.
    Use the native projection and require all eight 3-hour records/day.
    """
    import ee
    if not project.strip():
        raise ValueError("Enter an Earth Engine-enabled Google Cloud project ID.")
    if not (-60 < lat < 90 and -180 <= lon <= 180):
        raise ValueError("GLDAS coverage is land between 60°S and 90°N. Choose a valid land point.")
    idx = calendar_index(start, end)
    if idx[0] < pd.Timestamp("2000-01-01"):
        raise ValueError("GLDAS 2.1 begins in January 2000.")
    try:
        ee.Initialize(project=project.strip())
    except Exception:
        raise ValueError("Earth Engine initialization failed. Run 'earthengine authenticate' locally and verify the project has Earth Engine access.") from None
    images = ee.ImageCollection(GLDAS_COLLECTION).select("Qs_acc")
    projection = ee.Image(images.first()).projection()
    point = ee.Geometry.Point([float(lon), float(lat)])
    empty = ee.Image(images.first()).updateMask(ee.Image.constant(0))
    rows = []
    # Each Qs_acc value covers the preceding 3 hours; shift bounds by 3h.
    # Group into six-month server requests, avoiding per-image client downloads.
    for offset in range(0, len(idx), 6):
        months = [t.strftime("%Y-%m-%d") for t in idx[offset:offset+6]]

        def summarize(month):
            a = ee.Date(month)
            b = a.advance(1, "month")
            col = images.filterDate(a.advance(3, "hour"), b.advance(3, "hour"))
            safe = col.merge(ee.ImageCollection.fromImages([empty]))
            stack = safe.sum().rename("runoff_sum").addBands(safe.count().rename("valid_count"))
            stats = stack.reduceRegion(reducer=ee.Reducer.first(), geometry=point, crs=projection,
                                       maxPixels=10)
            return ee.Feature(None, {
                "date": a.format("YYYY-MM-dd"),
                "runoff_sum": stats.get("runoff_sum", -9999),
                "valid_count": stats.get("valid_count", 0),
                "expected_count": b.difference(a, "day").multiply(8)
            })
        try:
            response = ee.FeatureCollection(ee.List(months).map(summarize)).getInfo()
        except Exception as exc:
            # No credentials are included in the displayed error.
            raise ValueError("GLDAS retrieval failed. Verify connectivity, Earth Engine permissions/quota, land location and date range; try a shorter range.") from exc
        rows.extend(f["properties"] for f in response["features"])
        if progress:
            progress(min(offset+6, len(idx))/len(idx))
    raw = gldas_monthly_values(rows)
    if not raw["value"].notna().any():
        raise ValueError("No complete GLDAS runoff months at this point. It may be water, masked or outside archive coverage. Select a nearby land point or earlier dates.")
    return raw.sort_values("date"), {
        "source": "NASA GLDAS 2.1 Noah via Google Earth Engine", "latitude": float(lat), "longitude": float(lon),
        "collection": GLDAS_COLLECTION, "variable": "Qs_acc", "unit": "mm/day",
        "source_url": GLDAS_DOCS, "aggregation": "Sum of complete 3-hour accumulated surface runoff divided by calendar days; 1 kg/m² = 1 mm water equivalent.",
        "grid": "Native 0.25-degree land grid; no watershed routing."
    }


def parse_csv(frame, date_col, value_col, frequency):
    if date_col == value_col:
        raise ValueError("Date and value columns must differ.")
    out = frame[[date_col, value_col]].copy()
    out.columns = ["date", "value"]
    out["date"] = pd.to_datetime(out.date, errors="coerce", utc=True, format="mixed").dt.tz_convert(None).dt.normalize()
    out["value"] = pd.to_numeric(out.value, errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid_dates = int(out.date.isna().sum())
    invalid_values = int(out.value.isna().sum())
    out = out.dropna(subset=["date"]).sort_values("date")
    if out.empty:
        raise ValueError("No valid dates in the CSV. Use ISO YYYY-MM-DD dates.")
    if frequency == "monthly":
        if out.date.dt.to_period("M").duplicated().any():
            raise ValueError("Monthly CSV contains multiple rows in a month. Select daily frequency or provide one value per month.")
    elif out.date.duplicated().any():
        raise ValueError("Daily CSV contains repeated dates. Aggregate to one daily average per date before uploading.")
    return out, {"invalid_date_rows": invalid_dates, "missing_or_nonnumeric_values": invalid_values}


def to_monthly(raw, start, end, frequency, threshold=0.9, nonnegative=True):
    """Build regular MS grid, keep insufficient coverage as NaN (no imputation)."""
    idx = calendar_index(start, end)
    data = raw.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    data = data.loc[data.date.between(idx[0], month_end(idx[-1]))].copy()
    negatives = int((data.value < 0).sum())
    # Retain signed discharge if the user explicitly permits it.
    if nonnegative:
        data.loc[data.value < 0, "value"] = np.nan
    data["month"] = data.date.dt.to_period("M").dt.to_timestamp()
    if frequency == "daily":
        if data.date.duplicated().any():
            raise ValueError("Daily input must have unique dates.")
        vals = data.groupby("month").value
        qc = pd.DataFrame({"observed_mean": vals.mean(), "valid_count": vals.count()}).reindex(idx)
        qc["valid_count"] = qc.valid_count.fillna(0).astype(int)
        qc["expected_count"] = idx.days_in_month
        qc["coverage"] = qc.valid_count / qc.expected_count
        qc["value"] = qc.observed_mean.where(qc.coverage >= threshold)
    else:
        if data.month.duplicated().any():
            raise ValueError("Monthly input has duplicate months.")
        qc = data.set_index("month")[["value"]].reindex(idx)
        qc["observed_mean"] = qc.value
        if "valid_count" in data.columns and "expected_count" in data.columns:
            cols = data.set_index("month")
            qc["valid_count"] = cols.valid_count.reindex(idx).fillna(0).astype(int)
            qc["expected_count"] = cols.expected_count.reindex(idx).fillna(pd.Series(idx.days_in_month*8,index=idx)).astype(int)
        else:
            qc["valid_count"] = qc.value.notna().astype(int)
            qc["expected_count"] = 1
        qc["coverage"] = qc.valid_count / qc.expected_count
    qc.index.name = "month"
    if not qc.value.notna().any():
        raise ValueError("No usable monthly observations. Check dates, units and data coverage.")
    return qc, {"negative_records": negatives, "nonnegative_filter": nonnegative,
                "monthly_coverage_threshold": threshold if frequency == "daily" else ("100% for GLDAS" if "expected_count" in raw.columns else "One provided observation per month")}
