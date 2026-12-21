from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd
from forecasting import (fit_sarima,predict,holdout_test,rolling_validation,
                         seasonal_naive,errors,trim_series)
from visuals import forecast_figure,evaluation_figure,export_zip

BASE=Path(__file__).resolve().parents[1]
def series():
    df=pd.read_csv(BASE/"sample_data/synthetic_monthly_streamflow.csv",parse_dates=["date"])
    return df.set_index("date").value.asfreq("MS")

def test_holdout_no_leakage_and_correct_calendar():
    y=series()
    a,metrics,fit=holdout_test(y,12,"Seasonal AR",.95,True)
    altered=y.copy()
    altered.iloc[-12:]*=5
    b,_,_=holdout_test(altered,12,"Seasonal AR",.95,True)
    np.testing.assert_allclose(a.forecast,b.forecast)
    assert a.index.equals(y.index[-12:])
    assert int(metrics.iloc[0].n)==12
    assert fit.result.model.data.row_labels[-1]==y.index[-13]
    assert (a.lower<=a.forecast).all() and (a.upper>=a.forecast).all()

def test_missing_training_end_alignment_and_forecast_dates():
    y=series()
    y.iloc[-14:-12]=np.nan
    hold,_,_=holdout_test(y,12,"Seasonal AR",.95,True)
    assert hold.forecast.notna().all()
    assert hold.index.equals(y.index[-12:])
    fit=fit_sarima(y,"Seasonal AR")
    future=predict(fit,18,.9,True)
    assert future.index[0]==y.index[-1]+pd.DateOffset(months=1)
    assert len(future)==18 and (future.lower>=0).all()

def test_rolling_and_baseline():
    y=series()
    preds,metrics,status=rolling_validation(y,3,3,"Seasonal AR",.95,True)
    assert len(preds)==9 and status.status.eq("Completed").all()
    assert int(metrics.iloc[0].n)==9
    for idx,row in preds.iterrows():
        assert row.origin<idx
        assert row.seasonal_naive==y.loc[idx-pd.DateOffset(years=1)]
    train=y.iloc[:-12]
    idx=pd.date_range(train.index[-1]+pd.DateOffset(months=1),periods=24,freq="MS")
    p=seasonal_naive(train,idx)
    np.testing.assert_allclose(p.iloc[:12],p.iloc[12:])

def test_metrics_zero_missing_and_export():
    m=errors([0,1,2,np.nan],[0,2,2,100])
    assert m["n"]==3 and abs(m["MAE"]-1/3)<1e-10 and m["MAPE_pct"]==50
    y=series()
    test,metrics,_=holdout_test(y,12,"Seasonal AR",.95,True)
    fit=fit_sarima(y,"Seasonal AR")
    fc=predict(fit,12,.95,True)
    z=export_zip(y.rename("value").reset_index(),pd.DataFrame({"value":y}),fc,test,metrics,
                 pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),{"unit":"ft³/s"},
                 {"full":fit.diagnostics},{"forecast_chart":forecast_figure(y,fc,"ft³/s",.95)})
    with ZipFile(BytesIO(z)) as zipped:
        assert zipped.testzip() is None
        assert "metadata.json" in zipped.namelist()
        assert "future_forecast.csv" in zipped.namelist()
        assert "forecast_chart.html" in zipped.namelist()
