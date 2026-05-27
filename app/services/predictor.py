import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional
from app.ml.model_loader import ModelLoader
from app.parsing.scraper import parse_channel
from app.services.data_processing import process_old_data, process_new_data
from app.services.knn_replacement import knn_channel_replacement, knn_channel_replacement_new
from app.services.feature_engineering import adjust_subscribers_daily, categorize_subscribers
from app.core.config import settings

logger = logging.getLogger(__name__)

class PredictionService:
    def __init__(self):
        self.model_loader = ModelLoader.get_instance()
        self.parse_columns = settings.PARSE_COLUMNS

    def _get_channel_data(self, channel_name: str) -> Optional[pd.DataFrame]:
        """Поиск канала в загруженных датафреймах, иначе парсинг"""
        # Сначала ищем в train_parse_df
        df_train = self.model_loader.dataframes.get("train_parse_df")
        if df_train is not None and not df_train.empty:
            mask = df_train["CHANNEL_NAME"] == channel_name
            if mask.any():
                row = df_train[mask].iloc[0]
                return pd.DataFrame([row[["CHANNEL_NAME"] + self.parse_columns].to_dict()])

        # Затем в new_test_parse_df
        df_new_test = self.model_loader.dataframes.get("new_test_parse_df")
        if df_new_test is not None and not df_new_test.empty:
            mask = df_new_test["CHANNEL_NAME"] == channel_name
            if mask.any():
                row = df_new_test[mask].iloc[0]
                return pd.DataFrame([row[["CHANNEL_NAME"] + self.parse_columns].to_dict()])

        # Если нет – парсим
        logger.info(f"Канал {channel_name} не найден в данных, запускаем парсинг...")
        return parse_channel(channel_name)

    def _build_final_test_df(self, channel_name: str, cpm: float, date: str, channel_data: pd.DataFrame) -> pd.DataFrame:
        """Собирает DataFrame из входных данных и спарсенных признаков"""
        final_df = pd.DataFrame({
            "CHANNEL_NAME": [channel_name],
            "CPM": [cpm],
            "DATE": [date]
        })
        for col in self.parse_columns:
            if col in channel_data.columns:
                final_df[col] = channel_data[col].iloc[0]
            else:
                final_df[col] = 0  # значение по умолчанию
        return final_df

    def predict(self, channel_name: str, cpm: float, date: str) -> Dict[str, int]:
        """
        Возвращает словарь с предсказаниями: predicted_views, predicted_clicks, predicted_actions
        """
        # 1. Получаем данные канала (существующие или свежеспарсенные)
        channel_data = self._get_channel_data(channel_name)
        if channel_data is None or channel_data.empty:
            raise ValueError(f"Не удалось получить данные для канала {channel_name}")

        # 2. Формируем базовый DataFrame
        final_test_df = self._build_final_test_df(channel_name, cpm, date, channel_data)

        # 3. Определяем тип канала (old или new)
        is_old = False
        old_test_df = self.model_loader.dataframes.get("old_test_df")
        if old_test_df is not None and not old_test_df.empty:
            is_old = channel_name in old_test_df["CHANNEL_NAME"].values

        # 4. В зависимости от типа запускаем соответствующий пайплайн
        if is_old:
            result = self._predict_old(final_test_df)
        else:
            result = self._predict_new(final_test_df)

        # Округляем и приводим к int
        return {k: int(round(v)) for k, v in result.items()}

    def _predict_old(self, final_test_df: pd.DataFrame) -> Dict[str, float]:
        """Пайплайн для old каналов"""
        new_final_df_old = self.model_loader.dataframes.get("new_final_df_old")
        if new_final_df_old is None or new_final_df_old.empty:
            raise ValueError("Нет данных new_final_df_old для old каналов")

        # Обработка данных
        processed_df = process_old_data(final_test_df, new_final_df_old)

        # KNN замена канала при необходимости
        knn_numeric = ["subscribers_count", "estimated_er", "description_length",
                       "description_word_count", "title_length", "title_word_count"]
        knn_binary = ["has_photo", "is_public", "has_description", "description_has_links",
                      "description_has_emails", "description_has_phone", "description_has_emoji",
                      "title_has_numbers", "title_has_special_chars"]
        knn_cat = ["category", "er_category", "channel_size"]

        channel_name = final_test_df["CHANNEL_NAME"].iloc[0]
        if channel_name not in new_final_df_old["CHANNEL_NAME"].values:
            processed_df = knn_channel_replacement(
                new_final_df_old, processed_df,
                knn_numeric, knn_binary, knn_cat
            )

        # Предсказание (возвращает словарь с views, clicks, actions)
        return self._predict_old_views_clicks_actions(processed_df, new_final_df_old)

    def _predict_old_views_clicks_actions(self, processed_df: pd.DataFrame, train_df: pd.DataFrame) -> Dict[str, float]:
        model_actions = self.model_loader.models.get("old_actions")
        model_clicks = self.model_loader.models.get("old_clicks")
        model_views = self.model_loader.models.get("old_views")
        if None in (model_actions, model_clicks, model_views):
            raise ValueError("Не все модели для old каналов загружены")

        df = processed_df.copy()

        numeric_features = ['CPM', 'subscribers_count', 'estimated_er', 'description_length',
                            'description_word_count', 'title_length', 'title_word_count',
                            'day_of_year', 'week_of_year', 'month_sin', 'month_cos',
                            'dayofweek_sin', 'dayofweek_cos', 'dayofyear_sin', 'dayofyear_cos']
        binary_features = ['has_photo', 'is_public', 'has_description', 'description_has_links',
                        'description_has_emails', 'description_has_phone', 'description_has_emoji',
                        'title_has_numbers', 'title_has_special_chars', 'is_month_end', 'is_month_start',
                        'is_weekend', 'is_holiday', 'is_before_holiday', 'is_after_holiday',
                        'is_non_working_day', 'is_any_payday']
        cat_features = ['CHANNEL_NAME', 'category', 'er_category', 'channel_size', 'quarter',
                        'month', 'day_of_week', 'day_of_month']

        for col in numeric_features:
            if col not in df.columns:
                df[col] = 0
        for col in binary_features:
            if col not in df.columns:
                df[col] = 0
        for col in cat_features:
            if col not in df.columns:
                if col == 'CHANNEL_NAME':
                    df[col] = df.get('CHANNEL_NAME', 'unknown')
                elif col in ['category', 'er_category', 'channel_size']:
                    df[col] = 'unknown'
                else:
                    df[col] = 0

        X = df[numeric_features + cat_features + binary_features].copy()
        X[binary_features] = X[binary_features].astype(int)

        actions = model_actions.predict(X)[0]
        clicks = model_clicks.predict(X)[0]
        actions = max(actions, 0)
        clicks = max(clicks, 0)

        df['ACTIONS'] = actions
        df['CLICKS'] = clicks

        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        numeric_for_scaling = ['CPM', 'CLICKS', 'ACTIONS', 'subscribers_adjusted_5']
        available_train = [c for c in numeric_for_scaling if c in train_df.columns]
        if available_train:
            scaler.fit(train_df[available_train])
        available_test = [c for c in numeric_for_scaling if c in df.columns]
        if available_test:
            scaled = scaler.transform(df[available_test])
            for i, col in enumerate(available_test):
                df[f"{col}_scaled"] = scaled[:, i]

        if 'CPM_scaled' in df.columns and 'CLICKS_scaled' in df.columns:
            df['CPM_x_CLICKS'] = df['CPM_scaled'] * df['CLICKS_scaled']
        if 'CPM_scaled' in df.columns and 'ACTIONS_scaled' in df.columns:
            df['CPM_x_ACTIONS'] = df['CPM_scaled'] * df['ACTIONS_scaled']
        if 'CPM_scaled' in df.columns and 'subscribers_adjusted_5_scaled' in df.columns:
            df['CPM_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['subscribers_adjusted_5_scaled']
        if 'ACTIONS_scaled' in df.columns and 'subscribers_adjusted_5_scaled' in df.columns:
            df['ACTIONS_x_subscribers_adjusted_5'] = df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']
        if 'CLICKS_scaled' in df.columns and 'subscribers_adjusted_5_scaled' in df.columns:
            df['CLICKS_x_subscribers_adjusted_5'] = df['CLICKS_scaled'] * df['subscribers_adjusted_5_scaled']
        if 'CLICKS_scaled' in df.columns and 'ACTIONS_scaled' in df.columns:
            df['CLICKS_x_ACTIONS'] = df['CLICKS_scaled'] * df['ACTIONS_scaled']

        if all(col in df.columns for col in ['CPM_scaled', 'CLICKS_scaled', 'ACTIONS_scaled']):
            df['CPM_x_CLICKS_x_ACTIONS'] = df['CPM_scaled'] * df['CLICKS_scaled'] * df['ACTIONS_scaled']
        if all(col in df.columns for col in ['CPM_scaled', 'ACTIONS_scaled', 'subscribers_adjusted_5_scaled']):
            df['CPM_x_ACTIONS_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']
        if all(col in df.columns for col in ['CPM_scaled', 'CLICKS_scaled', 'subscribers_adjusted_5_scaled']):
            df['CPM_x_CLICKS_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['CLICKS_scaled'] * df['subscribers_adjusted_5_scaled']
        if all(col in df.columns for col in ['CLICKS_scaled', 'ACTIONS_scaled', 'subscribers_adjusted_5_scaled']):
            df['CLICKS_x_ACTIONS_x_subscribers_adjusted_5'] = df['CLICKS_scaled'] * df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']
        if all(col in df.columns for col in ['CPM_scaled', 'CLICKS_scaled', 'ACTIONS_scaled', 'subscribers_adjusted_5_scaled']):
            df['CPM_x_CLICKS_x_ACTIONS_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['CLICKS_scaled'] * df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']

        df['real_CPM'] = (np.expm1(df['CPM'] ** (1/3)) / 100)
        df['real_subscribers_adjusted_5'] = np.expm1(np.sqrt(df['subscribers_adjusted_5'])) / 10
        df['real_CLICKS'] = np.expm1(df['CLICKS'] ** (1/3)) / 100
        df['real_ACTIONS'] = np.expm1(df['ACTIONS'] ** (1/4)) / 100
        df['day_of_month_2'] = df['day_of_month']

        if 'real_ACTIONS' in train_df.columns:
            median_actions = train_df.groupby('CHANNEL_NAME')['real_ACTIONS'].median().to_dict()
            df['MEDIAN_real_ACTIONS'] = df['CHANNEL_NAME'].map(median_actions)
            if df['MEDIAN_real_ACTIONS'].isnull().any():
                overall_median = train_df['real_ACTIONS'].median()
                df['MEDIAN_real_ACTIONS'] = df['MEDIAN_real_ACTIONS'].fillna(overall_median)
        if 'real_CPM' in train_df.columns:
            median_cpm = train_df.groupby('CHANNEL_NAME')['real_CPM'].median().to_dict()
            df['MEDIAN_real_CPM'] = df['CHANNEL_NAME'].map(median_cpm)
            if df['MEDIAN_real_CPM'].isnull().any():
                overall_median = train_df['real_CPM'].median()
                df['MEDIAN_real_CPM'] = df['MEDIAN_real_CPM'].fillna(overall_median)
        if 'real_CLICKS' in train_df.columns:
            median_clicks = train_df.groupby('CHANNEL_NAME')['real_CLICKS'].median().to_dict()
            df['MEDIAN_real_CLICKS'] = df['CHANNEL_NAME'].map(median_clicks)
            if df['MEDIAN_real_CLICKS'].isnull().any():
                overall_median = train_df['real_CLICKS'].median()
                df['MEDIAN_real_CLICKS'] = df['MEDIAN_real_CLICKS'].fillna(overall_median)

        final_numeric = [
            'real_CPM', 'real_CLICKS', 'real_ACTIONS', 'real_subscribers_adjusted_5',
            'estimated_er', 'description_length', 'description_word_count',
            'title_length', 'title_word_count', 'day_of_year', 'week_of_year',
            'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos', 'dayofyear_sin', 'dayofyear_cos'
        ]
        interaction_features = [
            'CPM_x_CLICKS', 'CPM_x_ACTIONS', 'CPM_x_subscribers_adjusted_5',
            'ACTIONS_x_subscribers_adjusted_5', 'CLICKS_x_subscribers_adjusted_5',
            'CLICKS_x_ACTIONS', 'day_of_month_2',
            'CPM_x_CLICKS_x_ACTIONS', 'CPM_x_ACTIONS_x_subscribers_adjusted_5',
            'CPM_x_CLICKS_x_subscribers_adjusted_5', 'CLICKS_x_ACTIONS_x_subscribers_adjusted_5',
            'CPM_x_CLICKS_x_ACTIONS_x_subscribers_adjusted_5'
        ]
        median_features = ['MEDIAN_real_CLICKS', 'MEDIAN_real_ACTIONS', 'MEDIAN_real_CPM']
        all_numeric = final_numeric + interaction_features + median_features

        final_binary = binary_features
        final_cat = ['CHANNEL_NAME', 'category', 'er_category', 'channel_size_adjusted_5',
                    'quarter', 'month', 'day_of_week', 'day_of_month']

        for col in all_numeric:
            if col not in df.columns:
                df[col] = 0
        for col in final_binary:
            if col not in df.columns:
                df[col] = 0
        for col in final_cat:
            if col not in df.columns:
                if col == 'CHANNEL_NAME':
                    df[col] = df.get('CHANNEL_NAME', 'unknown')
                elif col in ['category', 'er_category', 'channel_size_adjusted_5']:
                    df[col] = 'unknown'
                else:
                    df[col] = 0

        X_views = df[all_numeric + final_cat + final_binary].copy()
        X_views[final_binary] = X_views[final_binary].astype(int)

        y_pred = model_views.predict(X_views)[0]
        views = max(np.expm1(y_pred), 0)

        return {"predicted_views": views, "predicted_clicks": clicks, "predicted_actions": actions}

    def _predict_new(self, final_test_df: pd.DataFrame) -> Dict[str, float]:
        """Пайплайн для new каналов"""
        new_final_df_new = self.model_loader.dataframes.get("new_final_df_new")
        if new_final_df_new is None or new_final_df_new.empty:
            raise ValueError("Нет данных new_final_df_new для new каналов")

        # 1. Обработка данных
        processed_df = process_new_data(final_test_df, new_final_df_new)

        # 2. Предсказание ACTIONS и CLICKS
        from app.services.data_processing import predict_actions_clicks_new
        processed_df = predict_actions_clicks_new(processed_df, self.model_loader.models)

        # 3. Создание взаимодействий
        from app.services.feature_engineering import create_interaction_features_new
        processed_df = create_interaction_features_new(processed_df, new_final_df_new)

        # 4. KNN замена канала
        channel_name = final_test_df["CHANNEL_NAME"].iloc[0]
        if channel_name not in new_final_df_new["CHANNEL_NAME"].values:
            processed_df = knn_channel_replacement_new(new_final_df_new, processed_df)

        # 5. Медианные признаки
        from app.services.feature_engineering import add_median_features_new
        processed_df = add_median_features_new(processed_df, new_final_df_new)

        # 6. Финальное предсказание VIEWS
        from app.services.data_processing import predict_views_new
        views = predict_views_new(processed_df, self.model_loader.models)
        clicks = processed_df["CLICKS"].iloc[0]
        actions = processed_df["ACTIONS"].iloc[0]

        return {"predicted_views": views, "predicted_clicks": clicks, "predicted_actions": actions}