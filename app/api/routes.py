import logging
from fastapi import APIRouter, HTTPException
from app.core.schemas import PredictionRequest, PredictionResponse
from app.services.predictor import PredictionService

logger = logging.getLogger(__name__)
router = APIRouter()

# Инициализация сервиса (синглтон)
predictor_service = PredictionService()

@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Основной эндпоинт для предсказания VIEWS, CLICKS и ACTIONS.
    """
    try:
        result = predictor_service.predict(
            channel_name=request.channel_name,
            cpm=request.cpm,
            date=request.date
        )
        return PredictionResponse(**result)
    except ValueError as e:
        logger.error(f"Ошибка валидации: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Внутренняя ошибка: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health():
    """Проверка работоспособности"""
    return {"status": "ok"}