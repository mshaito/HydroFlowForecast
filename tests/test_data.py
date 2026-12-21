from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from hydro_data import (calendar_index, to_monthly, parse_csv, parse_usgs_daily,
                        gldas_monthly_values, station_id, haversine_km)

BASE=Path(__file__).resolve().parents[1]

def test_daily_coverage_leap_year_and_negative_filter():
    dates=pd.date_range("2024-01-01","2024-03-31",freq="D")
    raw=pd.DataFrame({"date":dates,"value":2.0})
    raw.loc[raw.date.dt.month.eq(2) & raw.date.dt.day.le(5),"value"]=np.nan
    raw.loc[raw.date.eq(pd.Timestamp("2024-03-01")),"value"]=-10
    qc,meta=to_monthly(raw,"2024-01","2024-03","daily",.9,True)
    assert list(qc.expected_count)==[31,29,31]
    assert qc.iloc[0].value==2
    assert np.isnan(qc.iloc[1].value)
    assert qc.iloc[2].valid_count==30
    assert meta["negative_records"]==1
    qc2,_=to_monthly(raw,"2024-01","2024-03","daily",.8,False)
    assert np.isfinite(qc2.iloc[1].value)
    assert qc2.iloc[2].value<2

def test_duplicates_and_monthly_gaps():
    with pytest.raises(ValueError,match="multiple rows"):
        parse_csv(pd.DataFrame({"date":["2020-01-01","2020-01-28"],"value":[2,3]}),"date","value","monthly")
    raw,_=parse_csv(pd.DataFrame({"date":["2020-01-01","2020-03-01"],"value":[2,4]}),"date","value","monthly")
    qc,_=to_monthly(raw,"2020-01","2020-03","monthly")
    assert np.isnan(qc.iloc[1].value)
    assert qc.index.freqstr=="MS"

def test_gldas_accumulation_and_incomplete_month():
    rows=[{"date":"2024-02-01","runoff_sum":232,"valid_count":232,"expected_count":232},
          {"date":"2024-03-01","runoff_sum":100,"valid_count":247,"expected_count":248},
          {"date":"2024-04-01","valid_count":0,"expected_count":240}]
    raw=gldas_monthly_values(rows)
    assert raw.loc[0,"value"]==8
    assert raw.value.iloc[1:].isna().all()
    qc,_=to_monthly(raw,"2024-02","2024-04","monthly")
    assert qc.iloc[0].value==8
    assert qc.iloc[1].coverage==247/248

def test_usgs_select_series_and_approved_duplicate():
    def f(day,value,series,approval="Approved"):
        return {"properties":{"time":day,"value":value,"time_series_id":series,
                              "approval_status":approval,"unit_of_measure":"ft^3/s","last_modified":"2024-04-01"}}
    raw,meta=parse_usgs_daily([f("2024-01-01","1","A"),f("2024-01-01","5","A","Provisional"),
                              f("2024-01-02","2","A"),f("2024-01-01","20","B")])
    assert len(raw)==2 and raw.value.tolist()==[1,2]
    assert meta["selected_time_series"]=="A"
    assert meta["available_time_series"]==2

def test_sample_snapshot():
    p=BASE/"sample_data"
    raw,_=parse_csv(pd.read_csv(p/"usgs_trinity_dallas_daily_2015_2024.csv"),"date","value","daily")
    qc,_=to_monthly(raw,"2015-01","2024-12","daily",1)
    meta=json.loads((p/"usgs_sample_metadata.json").read_text())
    assert len(raw)==3653 and len(qc)==120 and qc.value.notna().sum()==120
    assert meta["station"]=="USGS-08057000"
    assert (qc.coverage==1).all()

def test_station_id_and_calendar():
    assert station_id("08057000")=="USGS-08057000"
    assert station_id("usgs-08057000")=="USGS-08057000"
    with pytest.raises(ValueError): station_id("abc")
    with pytest.raises(ValueError): calendar_index("2024-02","2024-01")
    assert haversine_km(32,-96,32,-96)==0
