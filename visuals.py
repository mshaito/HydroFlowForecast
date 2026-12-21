"""Plotly figures and in-memory ZIP exports."""
import io
import json
import zipfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go

BLUE = "#176B91"
TEAL = "#07877C"
ORANGE = "#D97706"
MUTED = "#64748B"

def base_layout(fig, unit, title):
    fig.update_layout(title=title, template="plotly_white", height=425,
                      margin={"l":45,"r":20,"t":60,"b":30},
                      yaxis_title=unit, xaxis_title="Month",
                      hovermode="x unified", legend={"orientation":"h","y":-0.20},
                      font={"family":"Arial, sans-serif","color":"#17354A"},
                      xaxis={"showgrid":False}, yaxis={"gridcolor":"#E3EBEF"})
    return fig

def band(fig, fc, confidence):
    fig.add_trace(go.Scatter(x=fc.index,y=fc.lower,mode="lines",line={"width":0},
                             hoverinfo="skip",showlegend=False,name="Lower"))
    fig.add_trace(go.Scatter(x=fc.index,y=fc.upper,mode="lines",line={"width":0},
                             fill="tonexty",fillcolor="rgba(8,135,124,0.18)",
                             name=f"{confidence:.0%} prediction interval",hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index,y=fc.forecast,mode="lines+markers",
                             line={"color":TEAL,"width":2.5},marker={"size":5},name="SARIMA forecast"))
    
def forecast_figure(y, fc, unit, confidence):
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=y.index,y=y,mode="lines",line={"color":BLUE,"width":2},
                             name="Historical",connectgaps=False))
    band(fig,fc,confidence)
    fig.add_vline(x=fc.index[0].timestamp()*1000,line_color=MUTED,line_dash="dot")
    return base_layout(fig,unit,"Historical series and future forecast")

def evaluation_figure(pred, unit, confidence, title="Holdout: forecast vs observed"):
    fig=go.Figure()
    band(fig,pred,confidence)
    fig.add_trace(go.Scatter(x=pred.index,y=pred.actual,mode="lines+markers",line={"color":BLUE,"width":2},
                             name="Observed",connectgaps=False))
    fig.add_trace(go.Scatter(x=pred.index,y=pred.seasonal_naive,mode="lines",
                             line={"color":ORANGE,"width":2,"dash":"dash"},name="Seasonal naive",connectgaps=False))
    return base_layout(fig,unit,title)

def history_figure(qc, unit):
    fig=go.Figure(go.Scatter(x=qc.index,y=qc.value,mode="lines+markers",
        marker={"size":3},line={"color":BLUE,"width":2},name="Usable monthly observations",connectgaps=False))
    rejected=qc.loc[qc.value.isna() & qc.observed_mean.notna()]
    if len(rejected):
        fig.add_trace(go.Scatter(x=rejected.index,y=rejected.observed_mean,mode="markers",
                                 marker={"color":ORANGE,"symbol":"x","size":8},name="Below coverage threshold"))
    return base_layout(fig,unit,"Monthly observations and coverage exclusions")

def export_zip(raw, qc, future, holdout, metrics, rolling, rolling_metrics, rolling_status,
               metadata, diagnostics, figures):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        def add_df(name,df,index=True):
            if df is not None and (len(df) or len(df.columns)):
                z.writestr(name,df.to_csv(index=index))
        add_df("source_observations.csv",raw,False)
        add_df("monthly_quality.csv",qc)
        add_df("future_forecast.csv",future)
        add_df("holdout_predictions.csv",holdout)
        add_df("holdout_metrics.csv",metrics,False)
        add_df("rolling_predictions.csv",rolling)
        add_df("rolling_metrics.csv",rolling_metrics,False)
        add_df("rolling_status.csv",rolling_status,False)
        for name, table in diagnostics.items():
            add_df(f"{name}_model_diagnostics.csv",table,False)
        z.writestr("metadata.json",json.dumps(metadata,indent=2,default=str,allow_nan=False))
        for name,fig in figures.items():
            z.writestr(f"{name}.html",fig.to_html(full_html=True,include_plotlyjs=True))
        z.writestr("README.txt","All forecast dates are monthly start dates. See metadata.json for source, units, model and evaluation settings.\n"
                   "Dates without usable observations remain blank. Prediction intervals use SARIMA assumptions, not guaranteed coverage.\n"
                   "Holdout and rolling metrics include the same-date seasonal naive comparison and all-observed SARIMA results.\n"
                   "Open HTML charts in a browser; they include Plotly offline.\n")
    return out.getvalue()
