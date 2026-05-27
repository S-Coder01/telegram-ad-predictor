from datetime import datetime
from pydantic import BaseModel, Field, field_validator

class PredictionRequest(BaseModel):
    cpm: float = Field(..., gt=0, description="CPM в рублях (положительное число)")
    channel_name: str = Field(..., min_length=1, description="Имя канала (например, 'durov')")
    date: str = Field(..., description="Дата в формате YYYY-MM-DD")

    @field_validator('date')
    @classmethod
    def validate_date(cls, v: str) -> str:
        try:
            datetime.strptime(v, '%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError('Дата должна быть в формате YYYY-MM-DD')

class PredictionResponse(BaseModel):
    predicted_views: int = Field(..., description="Предсказанное количество просмотров")
    predicted_clicks: int = Field(..., description="Предсказанное количество кликов")
    predicted_actions: int = Field(..., description="Предсказанное количество действий")