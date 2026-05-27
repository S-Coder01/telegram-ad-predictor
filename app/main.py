import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import FileResponse
from app.api.routes import router
from app.core.config import settings
from pathlib import Path

# Настройка логирования
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Запуск приложения...")
    from app.ml.model_loader import ModelLoader
    ModelLoader.get_instance()  # предзагрузка моделей и данных
    logger.info("Приложение готово к работе")
    yield
    # Shutdown
    logger.info("Завершение работы приложения")


# Создание приложения FastAPI с lifespan
app = FastAPI(
    title="Telegram Ad Predictor",
    description="Предсказание просмотров, кликов и действий рекламы в Telegram-каналах",
    version="2.0.0",
    lifespan=lifespan
)

# Подключение маршрутов API
app.include_router(router)


@app.get("/")
async def index():
    """Главная страница с формой для предсказаний"""
    templates_dir = Path(__file__).parent / "templates"
    index_path = templates_dir / "index.html"
    if not index_path.exists():
        raise FileNotFoundError(f"Файл {index_path} не найден")
    return FileResponse(index_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )