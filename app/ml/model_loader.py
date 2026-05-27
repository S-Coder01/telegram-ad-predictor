import pandas as pd
from pathlib import Path
import logging
from catboost import CatBoostRegressor
from app.core.config import settings

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None

    def __init__(self):
        self.models = {}
        self.dataframes = {}
        self._load_all()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_all(self):
        """Загрузка всех CSV и моделей"""
        self._load_dataframes()
        self._load_models()

    def _load_dataframes(self):
        for name, filename in settings.DATA_FILES.items():
            path = settings.DATA_DIR / filename
            if path.exists():
                self.dataframes[name] = pd.read_csv(path)
                logger.info(f"Загружен {name}: {len(self.dataframes[name])} строк")
            else:
                logger.warning(f"Файл {path} не найден")
                self.dataframes[name] = pd.DataFrame()

    def _load_models(self):
        for name, filename in settings.MODEL_PATHS.items():
            path = settings.MODELS_DIR / filename
            if path.exists():
                model = CatBoostRegressor()
                model.load_model(str(path))
                self.models[name] = model
                logger.info(f"Загружена модель {name}")
            else:
                logger.warning(f"Модель {path} не найдена")
                self.models[name] = None