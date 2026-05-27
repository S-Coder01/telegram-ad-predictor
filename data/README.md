# Данные для Telegram Ad Predictor

Этот каталог должен содержать следующие CSV-файлы (без них приложение не запустится):

- `train_parse_df.csv`
- `new_test_parse_df.csv`
- `old_test_df.csv`
- `clear_train_df_for_old.csv`
- `clear_train_df_for_new.csv`
- `new_final_df_old.csv`
- `new_final_df_new.csv`

## Скачивание

Вы можете скачать архив с данными по ссылке:  
**[[ссылка на Yandex disk]](https://disk.yandex.ru/d/08hKOBihckVLpw)**  

После скачивания распакуйте архив и поместите все CSV-файлы в эту папку (`data/`).

## Формат данных

Все файлы содержат признаки каналов, необходимые для обучения, предсказания моделей и правильной работы приложения.