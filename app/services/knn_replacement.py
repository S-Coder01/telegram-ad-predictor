import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors

def prepare_channel_features(df, numeric_features, binary_features, cat_features):
    """Агрегация признаков по каналам для KNN"""
    if df.empty:
        return pd.DataFrame(), []
    grouped = df.groupby('CHANNEL_NAME')
    results = []
    if numeric_features:
        num_agg = grouped[numeric_features].agg(['mean', 'median'])
        num_agg.columns = [f'{col[0]}_{col[1]}' for col in num_agg.columns]
        results.append(num_agg)
    if binary_features:
        binary_agg = {}
        for feat in binary_features:
            binary_agg[feat] = grouped[feat].apply(lambda x: x.mode()[0] if len(x.mode())>0 else 0)
        results.append(pd.DataFrame(binary_agg))
    if cat_features:
        cat_agg = {}
        for feat in cat_features:
            cat_agg[feat] = grouped[feat].apply(lambda x: x.mode()[0] if len(x.mode())>0 else 'unknown')
        results.append(pd.DataFrame(cat_agg))
    if not results:
        return pd.DataFrame(), []
    channel_features = pd.concat(results, axis=1).reset_index()
    all_features = [col for col in channel_features.columns if col != 'CHANNEL_NAME']
    return channel_features, all_features

def knn_channel_replacement(final_df, final_test_df, numeric_features, binary_features, cat_features):
    """Замена каналов KNN для old каналов"""
    if final_test_df.empty or final_df.empty:
        return final_test_df
    # Фильтрация
    final_df_filtered = final_df.copy()
    if 'is_public' in final_df_filtered.columns:
        final_df_filtered = final_df_filtered[final_df_filtered['is_public'] != 0]
    if 'channel_size' in final_df_filtered.columns:
        final_df_filtered = final_df_filtered[final_df_filtered['channel_size'] != 'unknown']

    train_features, all_feats = prepare_channel_features(final_df_filtered, numeric_features, binary_features, cat_features)
    if train_features.empty:
        return final_test_df

    test_channels = final_test_df['CHANNEL_NAME'].unique()
    train_channels = final_df_filtered['CHANNEL_NAME'].unique()
    channels_to_replace = [ch for ch in test_channels if ch not in train_channels]
    if not channels_to_replace:
        return final_test_df

    numeric_transformed = [f for f in all_feats if f.endswith('_mean') or f.endswith('_median')]
    binary_transformed = [f for f in binary_features if f in all_feats]
    cat_transformed = [f for f in cat_features if f in all_feats]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_transformed),
        ('bin', 'passthrough', binary_transformed),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_transformed)
    ])
    X_train = preprocessor.fit_transform(train_features[all_feats])
    nn = NearestNeighbors(n_neighbors=1, metric='cosine')
    nn.fit(X_train)

    mapping = {}
    for ch in channels_to_replace:
        ch_data = final_test_df[final_test_df['CHANNEL_NAME'] == ch]
        if ch_data.empty:
            continue
        agg = {}
        for f in numeric_features:
            mean_col = f'{f}_mean'
            median_col = f'{f}_median'
            if mean_col in all_feats:
                agg[mean_col] = ch_data[f].mean()
            if median_col in all_feats:
                agg[median_col] = ch_data[f].median()
        for f in binary_transformed:
            mode_val = ch_data[f].mode()
            agg[f] = mode_val[0] if len(mode_val)>0 else 0
        for f in cat_transformed:
            mode_val = ch_data[f].mode()
            agg[f] = mode_val[0] if len(mode_val)>0 else 'unknown'
        # Добавляем пропущенные колонки
        for col in all_feats:
            if col not in agg:
                if col in train_features.columns:
                    if col.endswith('_mean') or col.endswith('_median'):
                        agg[col] = train_features[col].mean()
                    elif col in binary_transformed:
                        agg[col] = train_features[col].mode()[0] if len(train_features[col].mode())>0 else 0
                    elif col in cat_transformed:
                        agg[col] = train_features[col].mode()[0] if len(train_features[col].mode())>0 else 'unknown'
        test_df = pd.DataFrame([agg])[all_feats]
        try:
            X_test = preprocessor.transform(test_df)
            dist, ind = nn.kneighbors(X_test)
            nearest = train_features.iloc[ind[0][0]]['CHANNEL_NAME']
            mapping[ch] = nearest
        except Exception:
            mapping[ch] = train_features.sample(1).iloc[0]['CHANNEL_NAME']
    if mapping:
        final_test_df = final_test_df.copy()
        final_test_df['CHANNEL_NAME'] = final_test_df['CHANNEL_NAME'].replace(mapping)
    return final_test_df

def knn_channel_replacement_new(final_df, final_test_df):
    """Замена каналов KNN для new каналов"""
    numeric_features = ['subscribers_count', 'estimated_er', 'description_length',
                        'description_word_count', 'title_length', 'title_word_count']
    binary_features = ['has_photo', 'is_public', 'has_description', 'description_has_links',
                       'description_has_emails', 'description_has_phone', 'description_has_emoji',
                       'title_has_numbers', 'title_has_special_chars']
    cat_features = ['category', 'er_category', 'channel_size']
    return knn_channel_replacement(final_df, final_test_df, numeric_features, binary_features, cat_features)