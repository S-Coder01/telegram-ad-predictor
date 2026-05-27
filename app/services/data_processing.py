import pandas as pd
import numpy as np
from app.services.feature_engineering import adjust_subscribers_daily, categorize_subscribers, cyclic_encode, cyclic_encode_doy

def process_old_data(final_test_df: pd.DataFrame, new_final_df_old: pd.DataFrame) -> pd.DataFrame:
    """Обработка данных для old каналов"""
    df = final_test_df.copy()
    # Приводим is_public к int
    df['is_public'] = df['is_public'].astype(int)
    # Если channel_size = unknown, обнуляем subscribers_count
    df.loc[df['channel_size'] == 'unknown', 'subscribers_count'] = np.nan

    features_to_nan = [
        'subscribers_count', 'category', 'estimated_er', 'er_category',
        'channel_size', 'has_photo', 'has_description', 'description_length',
        'description_word_count', 'description_has_links', 'description_has_emails',
        'description_has_phone', 'description_has_emoji', 'title_length',
        'title_word_count', 'title_has_numbers', 'title_has_special_chars'
    ]
    df.loc[df['is_public'] == 0, features_to_nan] = np.nan

    # Заполнение пропусков из new_final_df_old
    numeric_features = ['CPM', 'subscribers_count', 'estimated_er', 'description_length',
                        'description_word_count', 'title_length', 'title_word_count']
    binary_features = ['has_photo', 'is_public', 'has_description', 'description_has_links',
                       'description_has_emails', 'description_has_phone', 'description_has_emoji',
                       'title_has_numbers', 'title_has_special_chars']
    cat_features = ['CHANNEL_NAME', 'category', 'er_category', 'channel_size']

    for col in numeric_features:
        if col in df.columns and col in new_final_df_old.columns:
            df[col] = df[col].fillna(new_final_df_old[col].median())
    for col in cat_features + binary_features:
        if col in df.columns and col in new_final_df_old.columns:
            mode_val = new_final_df_old[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else 'MISSING'
            df[col] = df[col].fillna(fill_val)

    # Преобразование дат
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['day_of_year'] = df['DATE'].dt.dayofyear
    df['week_of_year'] = df['DATE'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['DATE'].dt.quarter
    df['month'] = df['DATE'].dt.month
    df['is_month_end'] = df['DATE'].dt.is_month_end.astype(int)
    df['is_month_start'] = df['DATE'].dt.is_month_start.astype(int)
    df['day_of_week'] = df['DATE'].dt.dayofweek

    special_working_days = pd.to_datetime(['2024-04-27', '2024-11-02', '2024-12-28', '2024-11-01'])
    df['is_weekend'] = ((df['DATE'].dt.dayofweek >= 5) & (~df['DATE'].isin(special_working_days))).astype(int)

    # Циклическое кодирование
    df['month_sin'], df['month_cos'] = cyclic_encode(df['month'], 12)
    df['dayofweek_sin'], df['dayofweek_cos'] = cyclic_encode(df['day_of_week'], 7)
    df['dayofyear_sin'], df['dayofyear_cos'] = cyclic_encode_doy(df['DATE'])

    # Праздники
    holidays_ru = ['2024-01-01','2024-01-02','2024-01-03','2024-01-04','2024-01-05','2024-01-06','2024-01-07','2024-01-08',
                   '2024-02-23','2024-03-08','2024-05-01','2024-05-09','2024-06-12','2024-11-04',
                   '2025-01-01','2025-01-02','2025-01-03','2025-01-04','2025-01-05','2025-01-06','2025-01-07','2025-01-08',
                   '2025-05-01','2025-05-09','2025-06-12','2025-11-04',
                   '2026-01-01','2026-01-02','2026-01-03','2026-01-04','2026-01-05','2026-01-06','2026-01-07','2026-01-08',
                   '2026-01-09','2026-05-01','2026-05-09','2026-06-12','2026-11-04']
    df['date_str'] = df['DATE'].dt.date.astype(str)
    df['is_holiday'] = df['date_str'].isin(holidays_ru).astype(int)
    # before/after holiday
    date_list = df['date_str'].tolist()
    df['is_before_holiday'] = [1 if i+1 < len(date_list) and date_list[i+1] in holidays_ru else 0 for i in range(len(date_list))]
    df['is_after_holiday'] = [1 if i-1 >= 0 and date_list[i-1] in holidays_ru else 0 for i in range(len(date_list))]
    df.drop('date_str', axis=1, inplace=True)

    df['is_non_working_day'] = (df['is_weekend'] | df['is_holiday']).astype(int)
    df['day_of_month'] = df['DATE'].dt.day
    df['is_any_payday'] = (((df['day_of_month'] >= 25) & (df['day_of_month'] <= 31)) |
                           ((df['day_of_month'] >= 9) & (df['day_of_month'] <= 15))).astype(int)

    # Преобразования CPM и subscribers_count
    df['CPM'] = np.log1p(df['CPM']*100)**3
    df['subscribers_count'] = np.log1p(df['subscribers_count']*10)**2

    # subscribers_adjusted
    temp = df.copy()
    temp['subscribers_count'] = (np.expm1(np.sqrt(temp['subscribers_count'])) / 10)
    temp = adjust_subscribers_daily(temp, growth_rate_daily=0.0075)
    df['subscribers_adjusted_5'] = temp['subscribers_adjusted']
    df['channel_size_adjusted_5'] = df['subscribers_adjusted_5'].apply(categorize_subscribers)
    df['subscribers_adjusted_5'] = np.log1p(df['subscribers_adjusted_5']*10)**2

    return df

def process_new_data(final_test_df: pd.DataFrame, new_final_df_new: pd.DataFrame) -> pd.DataFrame:
    """Обработка данных для new каналов (первая часть)"""
    df = final_test_df.copy()
    df['is_public'] = df['is_public'].astype(int)
    df.loc[df['channel_size'] == 'unknown', 'subscribers_count'] = np.nan

    features_to_nan = [
        'subscribers_count', 'category', 'estimated_er', 'er_category',
        'channel_size', 'has_photo', 'has_description', 'description_length',
        'description_word_count', 'description_has_links', 'description_has_emails',
        'description_has_phone', 'description_has_emoji', 'title_length',
        'title_word_count', 'title_has_numbers', 'title_has_special_chars'
    ]
    df.loc[df['is_public'] == 0, features_to_nan] = np.nan

    numeric_features = ['CPM', 'subscribers_count', 'estimated_er', 'description_length',
                        'description_word_count', 'title_length', 'title_word_count']
    binary_features = ['has_photo', 'is_public', 'has_description', 'description_has_links',
                       'description_has_emails', 'description_has_phone', 'description_has_emoji',
                       'title_has_numbers', 'title_has_special_chars']
    cat_features = ['CHANNEL_NAME', 'category', 'er_category', 'channel_size']

    for col in numeric_features:
        if col in df.columns and col in new_final_df_new.columns:
            df[col] = df[col].fillna(new_final_df_new[col].median())
    for col in cat_features + binary_features:
        if col in df.columns and col in new_final_df_new.columns:
            mode_val = new_final_df_new[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else 'MISSING'
            df[col] = df[col].fillna(fill_val)

    # Преобразование дат (аналогично old, код идентичен, можно вынести в общую функцию)
    df['DATE'] = pd.to_datetime(df['DATE'])
    df['day_of_year'] = df['DATE'].dt.dayofyear
    df['week_of_year'] = df['DATE'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['DATE'].dt.quarter
    df['month'] = df['DATE'].dt.month
    df['is_month_end'] = df['DATE'].dt.is_month_end.astype(int)
    df['is_month_start'] = df['DATE'].dt.is_month_start.astype(int)
    df['day_of_week'] = df['DATE'].dt.dayofweek

    special_working_days = pd.to_datetime(['2024-04-27', '2024-11-02', '2024-12-28', '2024-11-01'])
    df['is_weekend'] = ((df['DATE'].dt.dayofweek >= 5) & (~df['DATE'].isin(special_working_days))).astype(int)

    df['month_sin'], df['month_cos'] = cyclic_encode(df['month'], 12)
    df['dayofweek_sin'], df['dayofweek_cos'] = cyclic_encode(df['day_of_week'], 7)
    df['dayofyear_sin'], df['dayofyear_cos'] = cyclic_encode_doy(df['DATE'])

    holidays_ru = ['2024-01-01','2024-01-02','2024-01-03','2024-01-04','2024-01-05','2024-01-06','2024-01-07','2024-01-08',
                   '2024-02-23','2024-03-08','2024-05-01','2024-05-09','2024-06-12','2024-11-04',
                   '2025-01-01','2025-01-02','2025-01-03','2025-01-04','2025-01-05','2025-01-06','2025-01-07','2025-01-08',
                   '2025-05-01','2025-05-09','2025-06-12','2025-11-04',
                   '2026-01-01','2026-01-02','2026-01-03','2026-01-04','2026-01-05','2026-01-06','2026-01-07','2026-01-08',
                   '2026-01-09','2026-05-01','2026-05-09','2026-06-12','2026-11-04']
    df['date_str'] = df['DATE'].dt.date.astype(str)
    df['is_holiday'] = df['date_str'].isin(holidays_ru).astype(int)
    date_list = df['date_str'].tolist()
    df['is_before_holiday'] = [1 if i+1 < len(date_list) and date_list[i+1] in holidays_ru else 0 for i in range(len(date_list))]
    df['is_after_holiday'] = [1 if i-1 >= 0 and date_list[i-1] in holidays_ru else 0 for i in range(len(date_list))]
    df.drop('date_str', axis=1, inplace=True)

    df['is_non_working_day'] = (df['is_weekend'] | df['is_holiday']).astype(int)
    df['day_of_month'] = df['DATE'].dt.day
    df['is_any_payday'] = (((df['day_of_month'] >= 25) & (df['day_of_month'] <= 31)) |
                           ((df['day_of_month'] >= 9) & (df['day_of_month'] <= 15))).astype(int)

    df['CPM'] = np.log1p(df['CPM']*100)**3
    df['subscribers_count'] = np.log1p(df['subscribers_count']*10)**2

    temp = df.copy()
    temp['subscribers_count'] = (np.expm1(np.sqrt(temp['subscribers_count'])) / 10)
    temp = adjust_subscribers_daily(temp, growth_rate_daily=0.0075)
    df['subscribers_adjusted_5'] = temp['subscribers_adjusted']
    df['channel_size_adjusted_5'] = df['subscribers_adjusted_5'].apply(categorize_subscribers)
    df['subscribers_adjusted_5'] = np.log1p(df['subscribers_adjusted_5']*10)**2

    return df

def predict_actions_clicks_new(processed_df: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Предсказание ACTIONS и CLICKS для new каналов"""
    model_actions = models.get('new_actions')
    model_clicks = models.get('new_clicks')
    if None in (model_actions, model_clicks):
        raise ValueError("Модели new_actions или new_clicks не загружены")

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

    df['ACTIONS'] = model_actions.predict(X)
    df['CLICKS'] = model_clicks.predict(X)
    df['ACTIONS'] = np.maximum(df['ACTIONS'], 0)
    df['CLICKS'] = np.maximum(df['CLICKS'], 0)

    return df

def predict_views_new(processed_df: pd.DataFrame, models: dict) -> float:
    """Предсказание VIEWS для new каналов"""
    model = models.get('new_views')
    if model is None:
        raise ValueError("Модель new_views не загружена")

    df = processed_df.copy()
    numeric_features = [
        'real_CPM', 'real_CLICKS', 'real_ACTIONS', 'real_subscribers_adjusted_5',
        'estimated_er', 'description_length', 'description_word_count',
        'title_length', 'title_word_count', 'day_of_year', 'week_of_year',
        'month_sin', 'month_cos', 'dayofweek_sin', 'dayofweek_cos', 'dayofyear_sin', 'dayofyear_cos',
        'CPM_x_CLICKS', 'CPM_x_ACTIONS', 'ACTIONS_x_subscribers_adjusted_5',
        'CLICKS_x_subscribers_adjusted_5', 'day_of_month_2',
        'CPM_x_ACTIONS_x_subscribers_adjusted_5', 'CPM_x_CLICKS_x_subscribers_adjusted_5',
        'CLICKS_x_ACTIONS_x_subscribers_adjusted_5', 'real_CPM_x_real_CLICKS',
        'real_CPM_x_real_ACTIONS', 'real_CLICKS_x_real_subscribers_adjusted_5',
        'real_CLICKS_x_real_ACTIONS', 'real_CPM_x_real_ACTIONS_x_real_subscribers_adjusted_5',
        'real_CPM_x_real_CLICKS_x_real_subscribers_adjusted_5', 'MEDIAN_real_ACTIONS'
    ]
    binary_features = [
        'has_photo', 'is_public', 'has_description', 'description_has_links',
        'description_has_emails', 'description_has_phone', 'description_has_emoji',
        'title_has_numbers', 'title_has_special_chars', 'is_month_end', 'is_month_start',
        'is_weekend', 'is_holiday', 'is_before_holiday', 'is_after_holiday',
        'is_non_working_day', 'is_any_payday'
    ]
    cat_features = [
        'CHANNEL_NAME', 'category', 'er_category', 'channel_size_adjusted_5',
        'quarter', 'month', 'day_of_week', 'day_of_month'
    ]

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
            elif col in ['category', 'er_category', 'channel_size_adjusted_5']:
                df[col] = 'unknown'
            else:
                df[col] = 0

    X = df[numeric_features + cat_features + binary_features].copy()
    X[binary_features] = X[binary_features].astype(int)

    y_pred = model.predict(X)[0]
    views = max(np.expm1(y_pred), 0)
    return views