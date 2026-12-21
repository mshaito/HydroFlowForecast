from pathlib import Path
from streamlit.testing.v1 import AppTest
BASE=Path(__file__).resolve().parents[1]

def test_streamlit_offline_example_end_to_end():
    a=AppTest.from_file(str(BASE/"app.py"),default_timeout=120).run()
    assert not a.exception
    a.radio[0].set_value("Upload CSV").run()
    next(x for x in a.checkbox if "bundled real USGS" in x.label).check().run()
    assert not a.exception
    next(x for x in a.button if x.label=="Load data").click().run()
    assert not a.exception
    assert next(x for x in a.metric if x.label=="Usable months").value=="120"
    next(x for x in a.selectbox if x.label=="SARIMA specification").set_value("Seasonal AR").run()
    next(x for x in a.checkbox if x.label=="Advanced rolling validation").check().run()
    next(x for x in a.button if x.label=="Run forecast").click().run(timeout=120)
    assert not a.exception
    result=a.session_state.result_bundle
    assert len(result["future"])==12
    assert len(result["rolling"])==12
    assert len(result["test"])==12
    assert "Download results ZIP" in [x.label for x in a.get("download_button")]
