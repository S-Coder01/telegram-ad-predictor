import os
from pathlib import Path
from dotenv import load_dotenv

# Загружаем .env из корня проекта
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

class Settings:
    # Сервер
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", 8000))
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Пути к данным (относительно корня проекта)
    BASE_DIR: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"

    # Парсинг Telegram
    REQUEST_DELAY: float = float(os.getenv("REQUEST_DELAY", "0.5"))

    # Имена файлов
    DATA_FILES = {
        "train_parse_df": "train_parse_df.csv",
        "new_test_parse_df": "new_test_parse_df.csv",
        "old_test_df": "old_test_df.csv",
        "clear_train_df_for_old": "clear_train_df_for_old.csv",
        "clear_train_df_for_new": "clear_train_df_for_new.csv",
        "new_final_df_old": "new_final_df_old.csv",
        "new_final_df_new": "new_final_df_new.csv",
    }

    MODEL_PATHS = {
        "old_views": "boosting_model_old.cbm",
        "new_views": "boosting_model_new.cbm",
        "old_actions": "model_ACTIONS_old.cbm",
        "old_clicks": "model_CLICKS_old.cbm",
        "new_actions": "model_ACTIONS_new.cbm",
        "new_clicks": "model_CLICKS_new.cbm",
    }

    # Колонки, которые возвращает парсер
    PARSE_COLUMNS = [
        "subscribers_count", "category", "estimated_er", "er_category",
        "channel_size", "has_photo", "is_public", "has_description",
        "description_length", "description_word_count", "description_has_links",
        "description_has_emails", "description_has_phone", "description_has_emoji",
        "title_length", "title_word_count", "title_has_numbers", "title_has_special_chars"
    ]

settings = Settings()