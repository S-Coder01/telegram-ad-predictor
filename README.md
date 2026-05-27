# Telegram Ad Predictor

Сервис для предсказания просмотров (VIEWS), кликов (CLICKS) и действий (ACTIONS) рекламы в Telegram-каналах на основе CPM, даты и названия канала.  
Использует **CatBoost** модели, обученные на двух типах датасетов (old и new), и включает автоматический парсинг данных каналов через Telegram Bot API с ротацией токенов.

## Возможности

- Предсказание трёх метрик: просмотры, клики, действия.
- Автоматический парсинг Telegram-каналов (если данных нет в базе).
- Ротация нескольких токенов ботов для обхода лимитов.
- Веб-интерфейс (FastAPI + HTML/CSS) и REST API.
- Контейнеризация через Docker.
- Полное покрытие тестами (pytest).

## Важно: доступ к Telegram API

Для работы парсинга **новых каналов** (которых нет в загруженных CSV-файлах) требуется прямой доступ к Telegram API по протоколу HTTPS.  
Если вы находитесь в стране или сети, где Telegram заблокирован, парсинг будет недоступен (возвращается ошибка `400 Bad Request`).

**Рекомендации:**
- Используйте только каналы, уже присутствующие в файлах `data/` (для демонстрации предсказаний).
- При развёртывании на сервере убедитесь, что сервер имеет доступ к `api.telegram.org`.

> В текущей реализации предусмотрена ротация токенов и обработка ошибок, но она не может преодолеть блокировку на сетевом уровне.

## Технологии

- **Python 3.10** (также совместимо с 3.11, 3.12)
- **FastAPI** – веб-фреймворк
- **CatBoost** – градиентный бустинг
- **Pandas, NumPy, Scikit-learn** – обработка данных
- **Requests** – парсинг Telegram API
- **Pydantic** – валидация
- **Docker** – контейнеризация
- **Pytest** – тестирование

## Установка и запуск

### Локально

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/S-Coder01/telegram-ad-predictor.git
   cd telegram-ad-predictor
   ```

2. Создайте виртуальное окружение и активируйте его:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```

3. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```

4. Настройте переменные окружения: скопируйте `.env.example` в `.env` и добавьте ваши токены Telegram Bot API (получите у [@BotFather](https://t.me/BotFather)).
   ```bash
   cp .env.example .env
   # отредактируйте .env, укажите TG_BOT_TOKEN_0, TG_BOT_TOKEN_1 и т.д.
   ```

5. **Важно:** Скачайте файлы моделей и данных (см. разделы [data/README.md](data/README.md) и [models/README.md](models/README.md)) и поместите их в соответствующие папки.

6. Запустите приложение:
   ```bash
   uvicorn app.main:app --reload
   ```

7. Откройте в браузере: [http://localhost:8000](http://localhost:8000)

### Docker

1. Убедитесь, что файлы данных и моделей лежат в папках `data/` и `models/`.
2. Соберите образ и запустите контейнер:
   ```bash
   docker-compose up --build
   ```
3. Приложение будет доступно на `http://localhost:8000`.

## Тестирование

```bash
pytest tests/ -v
```

## 📂 Структура проекта

```
telegram-ad-predictor/
├── app/                # основной код приложения
├── data/               # CSV-файлы с данными (не включены в репозиторий)
├── models/             # обученные модели CatBoost (не включены в репозиторий)
├── scripts/            # вспомогательные скрипты (token_checker)
├── tests/              # тесты
├── .dockerignore
├── .env.example
├── .gitattributes
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── LICENSE
├── pytest.ini
├── README.md
└── requirements.txt
```

## Загрузка файлов данных и моделей

- **Данные**: **[[ссылка на Yandex disk]](https://disk.yandex.ru/d/08hKOBihckVLpw)** – положите содержимое в папку `data/`.
- **Модели**: **[[ссылка на Yandex disk]](https://disk.yandex.ru/d/zBGkNlRVeV4uhQ)**   – положите содержимое в папку `models/`.

Подробные инструкции см. в `data/README.md` и `models/README.md`.


## Лицензия

MIT

## Автор

Артём Мордвинов – amordvinov856@gmail.com – [\[ссылка на GitHub\]](https://github.com/S-Coder01)