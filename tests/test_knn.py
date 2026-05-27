import pytest
import pandas as pd
import numpy as np
from app.services.knn_replacement import knn_channel_replacement, knn_channel_replacement_new

def test_knn_channel_replacement_no_replacement():
    train_df = pd.DataFrame({
        'CHANNEL_NAME': ['ch1', 'ch2'],
        'subscribers_count': [1000, 2000],
        'estimated_er': [2.0, 3.0],
        'description_length': [100, 200],
        'description_word_count': [10, 20],
        'title_length': [20, 30],
        'title_word_count': [3, 4],
        'has_photo': [1, 0],
        'is_public': [1, 1],
        'has_description': [1, 1],
        'description_has_links': [0, 1],
        'description_has_emails': [0, 0],
        'description_has_phone': [0, 0],
        'description_has_emoji': [0, 0],
        'title_has_numbers': [0, 1],
        'title_has_special_chars': [0, 0],
        'category': ['A', 'B'],
        'er_category': ['high', 'medium'],
        'channel_size': ['small', 'medium'],
    })
    test_df = pd.DataFrame({
        'CHANNEL_NAME': ['ch1'],
        'subscribers_count': [1000],
        'estimated_er': [2.0],
        'description_length': [100],
        'description_word_count': [10],
        'title_length': [20],
        'title_word_count': [3],
        'has_photo': [1],
        'is_public': [1],
        'has_description': [1],
        'description_has_links': [0],
        'description_has_emails': [0],
        'description_has_phone': [0],
        'description_has_emoji': [0],
        'title_has_numbers': [0],
        'title_has_special_chars': [0],
        'category': ['A'],
        'er_category': ['high'],
        'channel_size': ['small'],
    })
    numeric = ['subscribers_count', 'estimated_er', 'description_length',
               'description_word_count', 'title_length', 'title_word_count']
    binary = ['has_photo', 'is_public', 'has_description', 'description_has_links',
              'description_has_emails', 'description_has_phone', 'description_has_emoji',
              'title_has_numbers', 'title_has_special_chars']
    cat = ['category', 'er_category', 'channel_size']
    result = knn_channel_replacement(train_df, test_df, numeric, binary, cat)
    # Так как канал ch1 уже есть в train_df, замены не будет
    assert result['CHANNEL_NAME'].iloc[0] == 'ch1'

def test_knn_channel_replacement_with_replacement():
    train_df = pd.DataFrame({
        'CHANNEL_NAME': ['ch1', 'ch2'],
        'subscribers_count': [1000, 2000],
        'estimated_er': [2.0, 3.0],
        'description_length': [100, 200],
        'description_word_count': [10, 20],
        'title_length': [20, 30],
        'title_word_count': [3, 4],
        'has_photo': [1, 0],
        'is_public': [1, 1],
        'has_description': [1, 1],
        'description_has_links': [0, 1],
        'description_has_emails': [0, 0],
        'description_has_phone': [0, 0],
        'description_has_emoji': [0, 0],
        'title_has_numbers': [0, 1],
        'title_has_special_chars': [0, 0],
        'category': ['A', 'B'],
        'er_category': ['high', 'medium'],
        'channel_size': ['small', 'medium'],
    })
    test_df = pd.DataFrame({
        'CHANNEL_NAME': ['new_channel'],
        'subscribers_count': [1500],
        'estimated_er': [2.5],
        'description_length': [150],
        'description_word_count': [15],
        'title_length': [25],
        'title_word_count': [3],
        'has_photo': [1],
        'is_public': [1],
        'has_description': [1],
        'description_has_links': [0],
        'description_has_emails': [0],
        'description_has_phone': [0],
        'description_has_emoji': [0],
        'title_has_numbers': [0],
        'title_has_special_chars': [0],
        'category': ['A'],
        'er_category': ['high'],
        'channel_size': ['small'],
    })
    numeric = ['subscribers_count', 'estimated_er', 'description_length',
               'description_word_count', 'title_length', 'title_word_count']
    binary = ['has_photo', 'is_public', 'has_description', 'description_has_links',
              'description_has_emails', 'description_has_phone', 'description_has_emoji',
              'title_has_numbers', 'title_has_special_chars']
    cat = ['category', 'er_category', 'channel_size']
    result = knn_channel_replacement(train_df, test_df, numeric, binary, cat)
    # Канал должен быть заменён на ближайший из train_df (ожидаем ch1 или ch2)
    assert result['CHANNEL_NAME'].iloc[0] in ['ch1', 'ch2']