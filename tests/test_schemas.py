import pytest
from pydantic import ValidationError
from app.core.schemas import PredictionRequest, PredictionResponse

def test_prediction_request_valid():
    req = PredictionRequest(cpm=100.5, channel_name="durov", date="2026-05-26")
    assert req.cpm == 100.5
    assert req.channel_name == "durov"
    assert req.date == "2026-05-26"

def test_prediction_request_invalid_cpm():
    with pytest.raises(ValidationError) as exc:
        PredictionRequest(cpm=-10, channel_name="durov", date="2026-05-26")
    assert "cpm" in str(exc.value)

def test_prediction_request_invalid_date_format():
    with pytest.raises(ValidationError) as exc:
        PredictionRequest(cpm=100, channel_name="durov", date="26-05-2026")
    assert "Дата должна быть в формате" in str(exc.value)

def test_prediction_request_empty_channel():
    with pytest.raises(ValidationError) as exc:
        PredictionRequest(cpm=100, channel_name="", date="2026-05-26")
    assert "channel_name" in str(exc.value)

def test_prediction_response():
    resp = PredictionResponse(predicted_views=1000, predicted_clicks=200, predicted_actions=50)
    assert resp.predicted_views == 1000
    assert resp.predicted_clicks == 200
    assert resp.predicted_actions == 50