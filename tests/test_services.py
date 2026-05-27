import pytest
import pandas as pd
import numpy as np
from app.services.feature_engineering import cyclic_encode, cyclic_encode_doy, adjust_subscribers_daily, categorize_subscribers
from app.services.data_processing import process_old_data, process_new_data

def test_cyclic_encode():
    series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    sin, cos = cyclic_encode(series, 12)
    assert len(sin) == 12
    assert np.allclose(sin[0], np.sin(2*np.pi*1/12))
    assert np.allclose(cos[0], np.cos(2*np.pi*1/12))

def test_categorize_subscribers():
    assert categorize_subscribers(100000) == 'large'
    assert categorize_subscribers(50000) == 'medium'
    assert categorize_subscribers(15000) == 'medium'
    assert categorize_subscribers(10000) == 'medium'
    assert categorize_subscribers(5000) == 'small'
    assert categorize_subscribers(1000) == 'small'
    assert categorize_subscribers(500) == 'micro'
    assert categorize_subscribers(0) == 'micro'

def test_adjust_subscribers_daily():
    df = pd.DataFrame({
        'DATE': pd.to_datetime(['2026-01-01', '2025-12-25', '2026-01-10']),
        'subscribers_count': [1000, 1000, 1000]
    })
    result = adjust_subscribers_daily(df, growth_rate_daily=0.01)
    # Для даты в прошлом (2025-12-25) подписчики должны уменьшиться
    assert result.loc[0, 'subscribers_adjusted'] == 1000  # базовая дата
    assert result.loc[1, 'subscribers_adjusted'] < 1000   # прошлое
    assert result.loc[2, 'subscribers_adjusted'] > 1000   # будущее

def test_process_old_data_with_mocks():
    # Создаём минимальные данные
    test_df = pd.DataFrame({
        'CHANNEL_NAME': ['test'],
        'CPM': [100],
        'DATE': ['2026-05-26'],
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
    new_final_df_old = pd.DataFrame({
        'CPM': [100],
        'subscribers_count': [15000],
        'estimated_er': [2.1],
        'description_length': [120],
        'description_word_count': [20],
        'title_length': [30],
        'title_word_count': [5],
        'has_photo': [1],
        'is_public': [1],
        'has_description': [1],
        'description_has_links': [0],
        'description_has_emails': [0],
        'description_has_phone': [0],
        'description_has_emoji': [0],
        'title_has_numbers': [0],
        'title_has_special_chars': [0],
        'CHANNEL_NAME': ['test'],
        'category': ['Технологии/IT/Программирование'],
        'er_category': ['medium'],
        'channel_size': ['medium'],
    })
    result = process_old_data(test_df, new_final_df_old)
    assert 'subscribers_adjusted_5' in result.columns
    assert 'channel_size_adjusted_5' in result.columns
    assert result['is_weekend'].iloc[0] in (0,1)
    assert result['is_holiday'].iloc[0] in (0,1)

def test_process_new_data():
    test_df = pd.DataFrame({
        'CHANNEL_NAME': ['test'],
        'CPM': [100],
        'DATE': ['2026-05-26'],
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
    new_final_df_new = test_df.copy()
    result = process_new_data(test_df, new_final_df_new)
    assert 'subscribers_adjusted_5' in result.columns
    assert result['CPM'].iloc[0] > 0