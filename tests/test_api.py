import pytest
from unittest.mock import patch, AsyncMock
from fastapi.testclient import TestClient

def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@patch("app.api.routes.predictor_service.predict")
def test_predict_endpoint_success(mock_predict, client):
    mock_predict.return_value = {
        "predicted_views": 12345,
        "predicted_clicks": 345,
        "predicted_actions": 89
    }
    payload = {
        "cpm": 150.0,
        "channel_name": "test_channel",
        "date": "2026-05-26"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_views"] == 12345
    assert data["predicted_clicks"] == 345
    assert data["predicted_actions"] == 89
    mock_predict.assert_called_once_with(channel_name="test_channel", cpm=150.0, date="2026-05-26")

@patch("app.api.routes.predictor_service.predict")
def test_predict_endpoint_validation_error(mock_predict, client):
    payload = {
        "cpm": -5,
        "channel_name": "test",
        "date": "2026-05-26"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # Validation error from Pydantic

@patch("app.api.routes.predictor_service.predict")
def test_predict_endpoint_service_error(mock_predict, client):
    mock_predict.side_effect = ValueError("Канал не найден")
    payload = {
        "cpm": 100,
        "channel_name": "unknown",
        "date": "2026-05-26"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "Канал не найден" in response.text

@patch("app.api.routes.predictor_service.predict")
def test_predict_endpoint_internal_error(mock_predict, client):
    mock_predict.side_effect = Exception("Unexpected error")
    payload = {
        "cpm": 100,
        "channel_name": "test",
        "date": "2026-05-26"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 500
    assert "Unexpected error" in response.text