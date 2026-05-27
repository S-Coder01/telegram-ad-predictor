import pytest
from unittest.mock import patch, MagicMock
from app.ml.model_loader import ModelLoader
from app.core.config import settings

@patch("app.ml.model_loader.pd.read_csv")
@patch("app.ml.model_loader.CatBoostRegressor")
def test_model_loader_loads_data_and_models(mock_catboost, mock_read_csv, tmp_path):
    # Мокаем пути
    settings.DATA_DIR = tmp_path / "data"
    settings.MODELS_DIR = tmp_path / "models"
    settings.DATA_DIR.mkdir()
    settings.MODELS_DIR.mkdir()
    # Создаём заглушки CSV
    for name, filename in settings.DATA_FILES.items():
        (settings.DATA_DIR / filename).touch()
    # Создаём заглушки .cbm
    for name, filename in settings.MODEL_PATHS.items():
        (settings.MODELS_DIR / filename).touch()

    mock_read_csv.return_value = MagicMock()
    mock_model = MagicMock()
    mock_catboost.return_value = mock_model

    loader = ModelLoader()
    assert len(loader.dataframes) == len(settings.DATA_FILES)
    assert len(loader.models) == len(settings.MODEL_PATHS)
    for model in loader.models.values():
        # Так как файлы существуют, модели должны загружаться
        assert model is not None  # но т.к. CatBoostRegressor() мокнут, это будет MagicMock