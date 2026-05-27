import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.ml.model_loader import ModelLoader
from app.services.predictor import PredictionService
import pandas as pd
import numpy as np

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def mock_model_loader(monkeypatch):
    """Мокаем ModelLoader, чтобы не загружались реальные модели и данные"""
    class MockModelLoader:
        _instance = None
        def __init__(self):
            self.models = {
                'old_views': None,
                'new_views': None,
                'old_actions': None,
                'old_clicks': None,
                'new_actions': None,
                'new_clicks': None,
            }
            self.dataframes = {
                'train_parse_df': pd.DataFrame(),
                'new_test_parse_df': pd.DataFrame(),
                'old_test_df': pd.DataFrame(),
                'clear_train_df_for_old': pd.DataFrame(),
                'clear_train_df_for_new': pd.DataFrame(),
                'new_final_df_old': pd.DataFrame(),
                'new_final_df_new': pd.DataFrame(),
            }
        @classmethod
        def get_instance(cls):
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    monkeypatch.setattr("app.ml.model_loader.ModelLoader", MockModelLoader)
    return MockModelLoader.get_instance()

@pytest.fixture
def sample_channel_data():
    return pd.DataFrame({
        'CHANNEL_NAME': ['test_channel'],
        'subscribers_count': [15000],
        'category': ['Технологии/IT/Программирование'],
        'estimated_er': [2.1],
        'er_category': ['medium'],
        'channel_size': ['medium'],
        'has_photo': [1],
        'is_public': [1],
        'has_description': [1],
        'description_length': [120],
        'description_word_count': [20],
        'description_has_links': [0],
        'description_has_emails': [0],
        'description_has_phone': [0],
        'description_has_emoji': [0],
        'title_length': [30],
        'title_word_count': [5],
        'title_has_numbers': [0],
        'title_has_special_chars': [0],
    })

@pytest.fixture
def mock_parse_channel(monkeypatch, sample_channel_data):
    async def mock_parse(channel_name):
        return sample_channel_data
    monkeypatch.setattr("app.parsing.scraper.parse_channel", mock_parse)
    return mock_parse