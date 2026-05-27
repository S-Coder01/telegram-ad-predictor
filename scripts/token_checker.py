import os
import time
from typing import List, Dict
import requests
from dotenv import load_dotenv

def check_single_token(token: str) -> Dict:
    try:
        response = requests.get(
            f"https://api.telegram.org/bot{token}/getMe",
            timeout=10
        )
        if response.status_code == 200:
            data = response.json()
            if data.get('ok'):
                return {
                    'valid': True,
                    'username': data['result'].get('username'),
                    'first_name': data['result'].get('first_name'),
                    'id': data['result'].get('id')
                }
            else:
                return {'valid': False, 'error': data.get('description', 'Unknown error')}
        elif response.status_code == 404:
            return {'valid': False, 'error': 'Invalid token (404 Not Found)'}
        elif response.status_code == 429:
            retry_after = response.headers.get('Retry-After', 'Unknown')
            return {'valid': False, 'error': f'Rate limited, retry after: {retry_after}s'}
        else:
            return {'valid': False, 'error': f'HTTP {response.status_code}'}
    except requests.exceptions.Timeout:
        return {'valid': False, 'error': 'Timeout'}
    except Exception as e:
        return {'valid': False, 'error': str(e)}

def check_all_tokens() -> List[Dict]:
    results = []
    for i in range(11):
        token_key = f"TG_BOT_TOKEN_{i}"
        token_value = os.getenv(token_key)
        if not token_value or token_value.startswith('your_bot_token'):
            results.append({
                'token_key': token_key,
                'status': 'not_set',
                'error': 'Token not set or has default value'
            })
            continue
        print(f"Проверка токена {token_key}...")
        result = check_single_token(token_value)
        if result['valid']:
            print(f"  ✓ Валидный: @{result['username']} (ID: {result['id']})")
            results.append({
                'token_key': token_key,
                'status': 'valid',
                'username': result['username'],
                'id': result['id']
            })
        else:
            print(f"  ✗ Невалидный: {result['error']}")
            results.append({
                'token_key': token_key,
                'status': 'invalid',
                'error': result['error']
            })
        time.sleep(0.5)
    return results

def main():
    print("=" * 60)
    print("Проверка Telegram Bot API токенов")
    print("=" * 60)
    if not os.path.exists('.env'):
        print("Файл .env не найден!")
        print("Создайте .env файл с токенами в формате:")
        print("TG_BOT_TOKEN_0=ваш_токен_0")
        print("TG_BOT_TOKEN_1=ваш_токен_1")
        print("...")
        return
    load_dotenv()
    results = check_all_tokens()
    print("\n" + "=" * 60)
    print("ИТОГИ:")
    print("=" * 60)
    valid_count = sum(1 for r in results if r['status'] == 'valid')
    invalid_count = sum(1 for r in results if r['status'] == 'invalid')
    not_set_count = sum(1 for r in results if r['status'] == 'not_set')
    print(f"Валидных токенов: {valid_count}")
    print(f"Невалидных токенов: {invalid_count}")
    print(f"Не установлено: {not_set_count}")
    if valid_count == 0:
        print("\n⚠️  ВНИМАНИЕ: Не загружено ни одного валидного токена!")
    elif valid_count < 3:
        print(f"\n⚠️  Рекомендуется добавить больше токенов (сейчас: {valid_count})")
    import json
    with open('token_check_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nРезультаты сохранены в token_check_results.json")

if __name__ == "__main__":
    main()