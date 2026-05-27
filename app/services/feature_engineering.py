import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def cyclic_encode(series, period):
    """Циклическое кодирование для признаков с фиксированным периодом"""
    values = series.values if isinstance(series, pd.Series) else series
    sin = np.sin(2 * np.pi * values / period)
    cos = np.cos(2 * np.pi * values / period)
    return sin, cos

def cyclic_encode_doy(dates_series):
    """Циклическое кодирование для дней года"""
    doy = dates_series.dt.dayofyear
    is_leap = dates_series.dt.is_leap_year
    period = np.where(is_leap, 366, 365)
    sin = np.sin(2 * np.pi * doy / period)
    cos = np.cos(2 * np.pi * doy / period)
    return sin, cos

def adjust_subscribers_daily(df, growth_rate_daily=0.0075):
    """Корректировка подписчиков на дату"""
    collection_date = pd.Timestamp('2026-01-01')
    df = df.copy()
    df['days_diff'] = (collection_date - df['DATE']).dt.days
    df['subscribers_adjusted'] = df['subscribers_count'].astype(float)
    mask_future = df['days_diff'] < 0
    df.loc[mask_future, 'subscribers_adjusted'] = (
        df.loc[mask_future, 'subscribers_count'] *
        ((1 + growth_rate_daily) ** abs(df.loc[mask_future, 'days_diff']))
    )
    mask_past = df['days_diff'] > 0
    df.loc[mask_past, 'subscribers_adjusted'] = (
        df.loc[mask_past, 'subscribers_count'] /
        ((1 + growth_rate_daily) ** df.loc[mask_past, 'days_diff'])
    )
    df = df.drop(columns=['days_diff'])
    return df

def categorize_subscribers(count):
    if count >= 100000:
        return 'large'
    elif count >= 10000:
        return 'medium'
    elif count >= 1000:
        return 'small'
    else:
        return 'micro'

def create_interaction_features_new(processed_df: pd.DataFrame, new_final_df_new: pd.DataFrame) -> pd.DataFrame:
    """Создание признаков взаимодействия для new каналов (масштабирование, реальные значения, взаимодействия)"""
    df = processed_df.copy()
    numeric_for_scaling = ['CPM', 'CLICKS', 'ACTIONS', 'subscribers_adjusted_5']
    # Обучаем scaler на train
    scaler = StandardScaler()
    available_train = [c for c in numeric_for_scaling if c in new_final_df_new.columns]
    if available_train:
        scaler.fit(new_final_df_new[available_train])
    available_test = [c for c in numeric_for_scaling if c in df.columns]
    if available_test:
        scaled = scaler.transform(df[available_test])
        for i, col in enumerate(available_test):
            df[f"{col}_scaled"] = scaled[:, i]

    # Взаимодействия
    if 'CPM_scaled' in df.columns and 'CLICKS_scaled' in df.columns:
        df['CPM_x_CLICKS'] = df['CPM_scaled'] * df['CLICKS_scaled']
    if 'CPM_scaled' in df.columns and 'ACTIONS_scaled' in df.columns:
        df['CPM_x_ACTIONS'] = df['CPM_scaled'] * df['ACTIONS_scaled']
    if 'ACTIONS_scaled' in df.columns and 'subscribers_adjusted_5_scaled' in df.columns:
        df['ACTIONS_x_subscribers_adjusted_5'] = df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']
    if 'CLICKS_scaled' in df.columns and 'subscribers_adjusted_5_scaled' in df.columns:
        df['CLICKS_x_subscribers_adjusted_5'] = df['CLICKS_scaled'] * df['subscribers_adjusted_5_scaled']
    if all(c in df.columns for c in ['CPM_scaled', 'ACTIONS_scaled', 'subscribers_adjusted_5_scaled']):
        df['CPM_x_ACTIONS_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']
    if all(c in df.columns for c in ['CPM_scaled', 'CLICKS_scaled', 'subscribers_adjusted_5_scaled']):
        df['CPM_x_CLICKS_x_subscribers_adjusted_5'] = df['CPM_scaled'] * df['CLICKS_scaled'] * df['subscribers_adjusted_5_scaled']
    if all(c in df.columns for c in ['CLICKS_scaled', 'ACTIONS_scaled', 'subscribers_adjusted_5_scaled']):
        df['CLICKS_x_ACTIONS_x_subscribers_adjusted_5'] = df['CLICKS_scaled'] * df['ACTIONS_scaled'] * df['subscribers_adjusted_5_scaled']

    # Обратные преобразования
    df['real_CPM'] = (np.expm1(df['CPM'] ** (1/3)) / 100)
    df['real_subscribers_adjusted_5'] = np.expm1(np.sqrt(df['subscribers_adjusted_5'])) / 10
    df['real_CLICKS'] = np.expm1(df['CLICKS'] ** (1/3)) / 100
    df['real_ACTIONS'] = np.expm1(df['ACTIONS'] ** (1/4)) / 100
    df['day_of_month_2'] = df['day_of_month']

    # Второй scaler для real-признаков
    real_features = ['real_CPM', 'real_CLICKS', 'real_ACTIONS', 'real_subscribers_adjusted_5']
    scaler2 = StandardScaler()
    available_train_real = [c for c in real_features if c in new_final_df_new.columns]
    if available_train_real:
        scaler2.fit(new_final_df_new[available_train_real])
    available_test_real = [c for c in real_features if c in df.columns]
    if available_test_real:
        scaled_real = scaler2.transform(df[available_test_real])
        for i, col in enumerate(available_test_real):
            df[f"{col}_scaled"] = scaled_real[:, i]

    # Взаимодействия real
    if 'real_CPM_scaled' in df.columns and 'real_CLICKS_scaled' in df.columns:
        df['real_CPM_x_real_CLICKS'] = df['real_CPM_scaled'] * df['real_CLICKS_scaled']
    if 'real_CPM_scaled' in df.columns and 'real_ACTIONS_scaled' in df.columns:
        df['real_CPM_x_real_ACTIONS'] = df['real_CPM_scaled'] * df['real_ACTIONS_scaled']
    if 'real_CLICKS_scaled' in df.columns and 'real_subscribers_adjusted_5_scaled' in df.columns:
        df['real_CLICKS_x_real_subscribers_adjusted_5'] = df['real_CLICKS_scaled'] * df['real_subscribers_adjusted_5_scaled']
    if 'real_CLICKS_scaled' in df.columns and 'real_ACTIONS_scaled' in df.columns:
        df['real_CLICKS_x_real_ACTIONS'] = df['real_CLICKS_scaled'] * df['real_ACTIONS_scaled']
    if all(c in df.columns for c in ['real_CPM_scaled', 'real_ACTIONS_scaled', 'real_subscribers_adjusted_5_scaled']):
        df['real_CPM_x_real_ACTIONS_x_real_subscribers_adjusted_5'] = df['real_CPM_scaled'] * df['real_ACTIONS_scaled'] * df['real_subscribers_adjusted_5_scaled']
    if all(c in df.columns for c in ['real_CPM_scaled', 'real_CLICKS_scaled', 'real_subscribers_adjusted_5_scaled']):
        df['real_CPM_x_real_CLICKS_x_real_subscribers_adjusted_5'] = df['real_CPM_scaled'] * df['real_CLICKS_scaled'] * df['real_subscribers_adjusted_5_scaled']

    return df

def add_median_features_new(processed_df: pd.DataFrame, new_final_df_new: pd.DataFrame) -> pd.DataFrame:
    """Добавление медианных признаков для new каналов"""
    df = processed_df.copy()
    if 'real_ACTIONS' in new_final_df_new.columns:
        median_actions = new_final_df_new.groupby('CHANNEL_NAME')['real_ACTIONS'].median().to_dict()
        df['MEDIAN_real_ACTIONS'] = df['CHANNEL_NAME'].map(median_actions)
        if df['MEDIAN_real_ACTIONS'].isnull().any():
            overall_median = new_final_df_new['real_ACTIONS'].median()
            df['MEDIAN_real_ACTIONS'] = df['MEDIAN_real_ACTIONS'].fillna(overall_median)
    return df