import pandas as pd
import numpy as np
import requests
import time
import re
import os
from typing import Dict, List, Optional
from dotenv import load_dotenv
from app.core.config import settings

load_dotenv(dotenv_path=settings.BASE_DIR / ".env")

class MultiTokenTelegramScraper:
    def __init__(self):
        self.tokens = self._load_tokens()
        if not self.tokens:
            raise ValueError("Не загружено ни одного токена Telegram Bot API")
        print(f"[INFO] Загружено токенов: {len(self.tokens)}")
        self.current_token_index = 0
        self.base_url = "https://api.telegram.org/bot"
        self.session = requests.Session()
        self.request_delay = settings.REQUEST_DELAY
        self.last_request = 0
        self.cache = {}
        self.cache_ttl = 3600

    def _load_tokens(self) -> List[str]:
        tokens = []
        for i in range(11):
            token_key = f"TG_BOT_TOKEN_{i}"
            token = os.getenv(token_key)
            if token and not token.startswith('your_bot_token'):
                tokens.append(token)
        return tokens

    def get_current_token(self) -> str:
        return self.tokens[self.current_token_index]

    def switch_to_next_token(self):
        self.current_token_index = (self.current_token_index + 1) % len(self.tokens)

    def make_request(self, method: str, params: Dict) -> Optional[Dict]:
        elapsed = time.time() - self.last_request
        if elapsed < self.request_delay:
            time.sleep(self.request_delay - elapsed)

        token = self.get_current_token()
        url = f"{self.base_url}{token}/{method}"

        try:
            response = self.session.get(url, params=params, timeout=10)
            self.last_request = time.time()

            if response.status_code == 200:
                return response.json()
            elif response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', 30))
                print(f"Rate limit for token {self.current_token_index}, waiting {retry_after}s...")
                time.sleep(retry_after)
                self.switch_to_next_token()
                return self.make_request(method, params)  # только здесь рекурсия
            else:
                print(f"HTTP {response.status_code} for token {self.current_token_index}")
                self.switch_to_next_token()
                return None
        except Exception as e:
            print(f"Request error for token {self.current_token_index} (check your network and token validity)")
            self.switch_to_next_token()
            time.sleep(1)
            return None

    def get_channel_data(self, channel_name: str) -> Optional[Dict]:
        cache_key = f"channel_{channel_name}"
        if cache_key in self.cache:
            cached_time, cached_data = self.cache[cache_key]
            if time.time() - cached_time < self.cache_ttl:
                return cached_data

        data = {'CHANNEL_NAME': channel_name, 'scraping_timestamp': time.time()}

        # Пробуем с @
        result = self.make_request('getChat', {'chat_id': f'@{channel_name}'})
        if not result or not result.get('ok'):
            result = self.make_request('getChat', {'chat_id': channel_name})

        if not result or not result.get('ok'):
            print(f"Не удалось получить данные о канале {channel_name}")
            return None

        chat = result['result']
        data.update({
            'telegram_id': chat.get('id'),
            'title': chat.get('title', ''),
            'username': chat.get('username', ''),
            'description': chat.get('description', ''),
            'type': chat.get('type'),
            'has_photo': 1 if chat.get('photo') else 0,
            'is_public': 1 if chat.get('type') == 'channel' else 0,
            'chat_success': True
        })

        # Подписчики
        members_result = self.make_request('getChatMembersCount', {'chat_id': f'@{channel_name}'})
        if not members_result or not members_result.get('ok'):
            members_result = self.make_request('getChatMembersCount', {'chat_id': channel_name})

        data['subscribers_count'] = members_result['result'] if (members_result and members_result.get('ok')) else 0

        # Категория и признаки
        text_for_category = f"{data.get('title', '')} {data.get('description', '')}"
        data['category'] = self._detect_category(text_for_category)
        data.update(self._extract_ml_features(data))
        data.update(self._estimate_engagement_metrics(data))

        self.cache[cache_key] = (time.time(), data)
        return data

    def _detect_category(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return 'Другое'

        text_lower = text.lower()
        text_clean = re.sub(r'[^\w\sа-яА-Яa-zA-Z]', ' ', text_lower)

        categories = {
            'Криптовалюты/Блокчейн': [
                'крипто', 'crypto', 'биткоин', 'bitcoin', 'btc', 'eth', 'ethereum',
                'блокчейн', 'blockchain', 'nft', 'web3', 'децентрализ', 'токен',
                'token', 'альткоин', 'altcoin', 'майнинг', 'mining', 'стейкинг',
                'staking', 'defi', 'daо', 'смарт-контракт', 'криптобиржа',
                'binance', 'bybit', 'okx', 'кошелек', 'wallet', 'airdrop',
                'airdrops', 'ido', 'ieo', 'криптоинвестиц', 'цифровые активы'
            ],
            'Новости/Политика': [
                'новости', 'news', 'политика', 'сми', 'media', 'пресса',
                'репортаж', 'информация', 'события', 'политик', 'власть',
                'правительство', 'оппозиц', 'выборы', 'партия', 'государство',
                'международные отношен', 'дипломат', 'конфликт', 'война',
                'санкц', 'экономическая политика', 'закон', 'законодательство',
                'госдума', 'президент', 'премьер', 'министр'
            ],
            'Бизнес/Финансы/Инвестиции': [
                'бизнес', 'business', 'стартап', 'предприниматель', 'инвестиц',
                'финансы', 'акции', 'трейдинг', 'рынок', 'экономика', 'банк',
                'деньги', 'прибыль', 'доход', 'капитал', 'фондовый рынок',
                'трейдер', 'инвестор', 'венчур', 'venture', 'фонд', 'ipo',
                'малый бизнес', 'корпорац', 'компания', 'финтех', 'fintech',
                'бухгалтер', 'налог', 'аудит', 'менеджмент', 'управление',
                'стратегия', 'консалтинг', 'банкинг'
            ],
            'Технологии/IT/Программирование': [
                'технологи', 'tech', 'гаджет', 'it', 'программир', 'разработк',
                'ai', 'искусственный интеллект', 'робот', 'автоматизац', 'software',
                'hardware', 'код', 'code', 'python', 'java', 'javascript', 'c++',
                'разработчик', 'developer', 'программист', 'смартфон', 'ноутбук',
                'компьютер', 'интернет', 'инновац', 'стартап', 'софт', 'приложение',
                'app', 'мобильное приложение', 'веб-разработка', 'data science',
                'машинное обучение', 'ml', 'big data', 'кибербезопасность', 'security',
                'облачные технологи', 'cloud', 'devops', 'frontend', 'backend'
            ],
            'Образование/Наука': [
                'образование', 'обучение', 'курс', 'education', 'знание',
                'учеба', 'школа', 'университет', 'наука', 'студент', 'учитель',
                'преподаватель', 'лекц', 'семинар', 'вебинар', 'онлайн-курс',
                'репетитор', 'математика', 'физика', 'химия', 'биология',
                'история', 'литература', 'язык', 'language', 'английский',
                'саморазвитие', 'психология обучения', 'методика', 'педагог',
                'академия', 'институт', 'колледж', 'диплом', 'экзамен'
            ],
            'Здоровье/Медицина': [
                'здоровье', 'health', 'медицина', 'врач', 'лечение', 'диета',
                'медик', 'больница', 'клиника', 'диагностика', 'профилактика',
                'витамин', 'болезнь', 'лекарство', 'аптека', 'стоматолог',
                'терапевт', 'хирург', 'психическое здоровье', 'психиатр',
                'психолог', 'терапия', 'реабилитация', 'кармиолог', 'невролог',
                'онколог', 'педиатр', 'гинеколог', 'уролог', 'офтальмолог',
                'лор', 'анализ', 'диагноз', 'симптом', 'пациент'
            ],
            'Спорт/Фитнес': [
                'спорт', 'sport', 'футбол', 'football', 'хоккей', 'hockey',
                'баскетбол', 'basketball', 'теннис', 'tennis', 'бокс', 'boxing',
                'mma', 'ufc', 'единоборств', 'борьба', 'волейбол', 'гандбол',
                'плавание', 'swimming', 'легкая атлетика', 'тяжелая атлетика',
                'фитнес', 'тренировка', 'workout', 'атлет', 'чемпион',
                'чемпионат', 'турнир', 'олимпиада', 'олимпийск', 'соревнован',
                'команда', 'игрок', 'тренер', 'стадион', 'арена'
            ],
            'Путешествия/Туризм': [
                'путешеств', 'travel', 'туризм', 'отдых', 'отпуск', 'страна',
                'город', 'достопримечатель', 'отель', 'hotel', 'авиабилет',
                'виза', 'паспорт', 'курорт', 'пляж', 'горы', 'экскурс',
                'гид', 'backpacking', 'роадтрип', 'автопутешеств', 'кемпинг',
                'хостел', 'аэропорт', 'билет', 'бронирование', 'ландшафт',
                'море', 'океан', 'остров', 'континент', 'маршрут', 'направление',
                'сафари', 'дайвинг', 'сноркелинг', 'альпинизм'
            ],
            'Развлечения/Юмор/Мемы': [
                'юмор', 'развлечения', 'мем', 'fun', 'прикол', 'шутк',
                'смех', 'комедия', 'розыгрыш', 'stand-up', 'стендап',
                'анекдот', 'пародия', 'сатира', 'развлекатель', 'досуг',
                'развлечь', 'веселье', 'юморист', 'комик', 'скетч', 'sketch',
                'comedy', 'humor', 'laugh', 'смешной', 'смешно', 'забавный',
                'прикольный', 'смешинка', 'юмористический', 'пошлый юмор',
                'черный юмор', 'сатирический'
            ],
            'Игры/Киберспорт': [
                'игр', 'game', 'гейм', 'киберспорт', 'esports', 'stream',
                'твич', 'twitch', 'стример', 'steam', 'playstation', 'xbox',
                'консоль', 'рpg', 'ммо', 'стратегия', 'шутер', 'fps',
                'косплей', 'cosplay', 'геймер', 'gamer', 'летсплей', 'letsplay',
                'дота', 'dota', 'контр-страйк', 'cs', 'ксп', 'world of warcraft',
                'майнкрафт', 'minecraft', 'гонк', 'racing', 'симулятор',
                'выживание', 'survival', 'хоррор', 'horror', 'инди-игры',
                'мобильные игры', 'настольные игры', 'нарды', 'шахматы'
            ],
            'Красота/Мода/Стиль': [
                'красот', 'beauty', 'мода', 'fashion', 'стиль', 'style',
                'макияж', 'makeup', 'косметика', 'косметолог', 'парикмахер',
                'стилист', 'визажист', 'бьюти', 'уход за кожей', 'skincare',
                'волос', 'hair', 'ногт', 'nail', 'парфюм', 'perfume',
                'одежд', 'clothes', 'обувь', 'shoes', 'аксессуар', 'тренд',
                'лук', 'look', 'образ', 'шопинг', 'shopping', 'бренд',
                'люксовый', 'luxury', 'гламур', 'glamour', 'стильный',
                'модный', 'трендовый', 'вкус', 'эстетика'
            ],
            'Кулинария/Рецепты/Еда': [
                'кулинар', 'cooking', 'рецепт', 'recipe', 'еда', 'food',
                'готовка', 'кухня', 'пища', 'блюдо', 'десерт', 'выпечка',
                'bakery', 'ресторан', 'restaurant', 'кафе', 'бар', 'bar',
                'напиток', 'drink', 'алкоголь', 'wine', 'вино', 'пиво',
                'beer', 'кофе', 'coffee', 'чай', 'tea', 'продукт', 'ингредиент',
                'повар', 'chef', 'гастроном', 'гастрономия', 'вкусно',
                'вкусный', 'приготовление', 'меню', 'завтрак', 'обед', 'ужин',
                'закуска', 'салат', 'суп', 'горячее', 'гарнир'
            ],
            'Авто/Мото/Техника': [
                'авто', 'auto', 'автомобил', 'car', 'машина', 'мото',
                'moto', 'мотоцикл', 'motorcycle', 'тюнинг', 'tuning',
                'ремонт', 'repair', 'запчасти', 'spare parts', 'драг',
                'drag', 'дрифт', 'drift', 'бензин', 'gasoline', 'дизель',
                'электромобил', 'ev', 'тесла', 'tesla', 'шины', 'tires',
                'масло', 'oil', 'сервис', 'service', 'гараж', 'garage',
                'автолюбитель', 'водитель', 'двигатель', 'engine', 'трансмиссия',
                'подвеска', 'кузов', 'салон', 'тест-драйв', 'обзор'
            ],
            'Недвижимость/Строительство/Дизайн': [
                'недвижимость', 'real estate', 'квартир', 'apartment',
                'дом', 'house', 'строительство', 'construction', 'ремонт',
                'renovation', 'дизайн интерьера', 'interior design',
                'архитектура', 'architecture', 'ипотека', 'mortgage',
                'аренда', 'rent', 'покупка', 'sale', 'рынок недвижимости',
                'застройщик', 'developer', 'проект', 'project', 'планировка',
                'коттедж', 'таунхаус', 'коммерческая недвижимость',
                'офис', 'склад', 'помещение', 'участок', 'земля',
                'мебель', 'furniture', 'отделка', 'материал'
            ],
            'Музыка/Искусство/Культура': [
                'музык', 'music', 'искусство', 'art', 'культура', 'culture',
                'артист', 'artist', 'группа', 'band', 'альбом', 'album',
                'концерт', 'concert', 'фестиваль', 'festival', 'выставка',
                'exhibition', 'кино', 'cinema', 'фильм', 'movie', 'театр',
                'theatre', 'танец', 'dance', 'живопись', 'painting', 'скульптура',
                'фотограф', 'photography', 'литература', 'поэзия', 'поэт',
                'писатель', 'артхаус', 'классика', 'современное искусство'
            ],
            'Активный отдых': [
                'активный отдых', 'outdoor', 'поход', 'hiking', 'кемпинг', 'camping',
                'рыбалка', 'fishing', 'охота', 'hunting', 'велотур', 'cycling',
                'рафтинг', 'rafting', 'каякинг', 'kayaking', 'серфинг', 'surfing',
                'сноуборд', 'snowboard', 'лыжи', 'skiing', 'сноубординг',
                'горнолыжный', 'альпинизм', 'mountaineering', 'скалолазание',
                'rock climbing', 'экстрим', 'extreme', 'адреналин', 'adrenaline',
                'приключен', 'adventure', 'экспедиция', 'походный'
            ],
            'Психология/Саморазвитие/Мотивация': [
                'психология', 'psychology', 'саморазвитие', 'self-development',
                'мотивация', 'motivation', 'коучинг', 'coaching', 'тренинг',
                'training', 'медитация', 'meditation', 'осознанность', 'mindfulness',
                'личный рост', 'personal growth', 'успех', 'success', 'цели',
                'goals', 'привычк', 'habits', 'продуктивность', 'productivity',
                'тайм-менеджмент', 'time management', 'стресс', 'stress',
                'эмоции', 'отношения', 'отношен', 'семья', 'любовь',
                'уверенность', 'уверенность в себе', 'психолог', 'терапия'
            ],
            'Маркетинг/Реклама/SMM': [
                'маркетинг', 'marketing', 'реклам', 'advert', 'smm',
                'таргет', 'таргетированная реклама', 'контент-маркетинг',
                'лидогенерация', 'lead generation', 'брендинг', 'branding',
                'продаж', 'sales', 'конверсия', 'conversion', 'трафик',
                'traffic', 'сео', 'seo', 'aso', 'продвижение', 'promotion',
                'копирайтинг', 'copywriting', 'воронка продаж', 'sales funnel',
                'crm', 'email-маркетинг', 'социальные сети', 'social media',
                'инстаграм', 'instagram', 'ютуб', 'youtube', 'тикток', 'tiktok'
            ],
            'Эзотерика/Астрология': [
                'эзотерик', 'эзотерика', 'астролог', 'астрология', 'гороскоп',
                'horoscope', 'знак зодиака', 'зодиак', 'таролог', 'таро',
                'нумеролог', 'нумерология', 'магия', 'magic', 'колдовство',
                'ведьма', 'witch', 'экстрасенс', 'экстрасенсорный',
                'парапсихолог', 'паранормальн', 'паранормальное',
                'мистика', 'mystic', 'спиритизм', 'spiritualism',
                'реинкарнация', 'реинкарнац', 'карма', 'karma',
                'чакра', 'chakra', 'энергия', 'energy', 'биополе'
            ],
            'Религия/Духовность': [
                'религи', 'religion', 'бог', 'god', 'храм', 'церков', 'church',
                'мечеть', 'mosque', 'синагога', 'synagogue', 'молитв', 'prayer',
                'вера', 'faith', 'духовность', 'spirituality', 'духовный',
                'spiritual', 'богослов', 'теолог', 'theology', 'священник',
                'priest', 'пастор', 'pastor', 'имам', 'раввин', 'rabbi',
                'библия', 'bible', 'коран', 'quran', 'тора', 'torah',
                'проповедь', 'sermon', 'исповедь', 'confession',
                'пост', 'fasting', 'праздник', 'religious holiday'
            ],
            'Право/Юриспруденция': [
                'право', 'law', 'юриспруденция', 'jurisprudence', 'юрист',
                'lawyer', 'адвокат', 'attorney', 'закон', 'law', 'суд',
                'court', 'правоведение', 'законодательство', 'legislation',
                'нотариус', 'notary', 'прокурор', 'prosecutor', 'следователь',
                'investigator', 'договор', 'contract', 'иск', 'lawsuit',
                'арбитраж', 'arbitration', 'конституция', 'constitution',
                'кодекс', 'code', 'преступление', 'crime', 'наказание',
                'punishment', 'штраф', 'fine', 'сделка', 'deal'
            ],
            'Экология/Природа': [
                'эколог', 'ecology', 'природ', 'nature', 'климат', 'climate',
                'защита окружающей среды', 'environmental protection',
                'экологичный', 'eco-friendly', 'устойчивое развитие',
                'sustainable development', 'зеленый', 'green', 'переработка',
                'recycling', 'отходы', 'waste', 'загрязнение', 'pollution',
                'сохранение природы', 'nature conservation', 'биоразнообразие',
                'biodiversity', 'экосистема', 'ecosystem', 'флора', 'flora',
                'фауна', 'fauna', 'заповедник', 'reserve', 'национальный парк',
                'national park', 'лес', 'forest', 'океан', 'ocean'
            ],
            'Животные/Питомцы': [
                'животн', 'animal', 'питомец', 'pet', 'кошка', 'cat',
                'собака', 'dog', 'ветеринар', 'veterinarian', 'ветеринария',
                'ветеринария', 'котенок', 'kitten', 'щенок', 'puppy',
                'птица', 'bird', 'рыбка', 'fish', 'грызун', 'rodent',
                'хомяк', 'hamster', 'морская свинка', 'guinea pig',
                'шиншилла', 'chinchilla', 'кролик', 'rabbit', 'лошадь',
                'horse', 'попугай', 'parrot', 'аквариум', 'aquarium',
                'террариум', 'terrarium', 'дрессировка', 'training',
                'уход за животными', 'pet care', 'корм', 'pet food'
            ]
        }

        category_counts = {}
        for category_name, keywords in categories.items():
            count = 0
            for keyword in keywords:
                if ' ' in keyword:
                    if keyword in text_lower:
                        count += 1
                else:
                    pattern = r'\b' + re.escape(keyword) + r'\w*'
                    if re.search(pattern, text_clean):
                        count += 1
            if count > 0:
                category_counts[category_name] = count

        if not category_counts:
            return 'Другое'
        max_count = max(category_counts.values())
        best_categories = [cat for cat, count in category_counts.items() if count == max_count]
        return best_categories[0]

    def _extract_ml_features(self, data: Dict) -> Dict:
        features = {}
        description = data.get('description', '')
        if description:
            features.update({
                'has_description': 1,
                'description_length': len(description),
                'description_word_count': len(description.split()),
                'description_has_links': 1 if 'http' in description.lower() else 0,
                'description_has_emails': 1 if '@' in description and '.' in description else 0,
                'description_has_phone': 1 if re.search(r'[\d\s\-\(\)]{7,}', description) else 0,
                'description_has_emoji': 1 if any(ord(c) > 127 for c in description) else 0,
            })
        else:
            features.update({
                'has_description': 0,
                'description_length': 0,
                'description_word_count': 0,
                'description_has_links': 0,
                'description_has_emails': 0,
                'description_has_phone': 0,
                'description_has_emoji': 0,
            })

        title = data.get('title', '')
        if title:
            features.update({
                'title_length': len(title),
                'title_word_count': len(title.split()),
                'title_has_numbers': 1 if any(c.isdigit() for c in title) else 0,
                'title_has_special_chars': 1 if any(not c.isalnum() and c not in ' -_' for c in title) else 0,
            })
        else:
            features.update({
                'title_length': 0,
                'title_word_count': 0,
                'title_has_numbers': 0,
                'title_has_special_chars': 0,
            })

        subscribers = data.get('subscribers_count', 0)
        features['subscribers_count'] = subscribers
        if subscribers >= 100000:
            features['channel_size'] = 'large'
        elif subscribers >= 10000:
            features['channel_size'] = 'medium'
        elif subscribers >= 1000:
            features['channel_size'] = 'small'
        else:
            features['channel_size'] = 'micro'

        features.update({
            'has_photo': data.get('has_photo', 0),
            'is_public': data.get('is_public', 0),
        })
        return features

    def _estimate_engagement_metrics(self, data: Dict) -> Dict:
        metrics = {}
        category = data.get('category', 'Другое')
        subscribers = data.get('subscribers_count')

        base_er_by_category = {
            'Криптовалюты/Блокчейн': 2.8,
            'Развлечения/Юмор/Мемы': 3.2,
            'Игры/Киберспорт': 2.9,
            'Музыка/Искусство/Культура': 2.5,
            'Новости/Политика': 1.7,
            'Бизнес/Финансы/Инвестиции': 1.6,
            'Технологии/IT/Программирование': 2.1,
            'Образование/Наука': 1.9,
            'Здоровье/Медицина': 1.8,
            'Спорт/Фитнес': 2.0,
            'Путешествия/Туризм': 2.2,
            'Красота/Мода/Стиль': 2.4,
            'Кулинария/Рецепты/Еда': 2.3,
            'Авто/Мото/Техника': 1.9,
            'Недвижимость/Строительство/Дизайн': 1.5,
            'Активный отдых': 2.1,
            'Психология/Саморазвитие/Мотивация': 2.0,
            'Маркетинг/Реклама/SMM': 1.8,
            'Эзотерика/Астрология': 2.7,
            'Религия/Духовность': 1.4,
            'Право/Юриспруденция': 1.3,
            'Экология/Природа': 1.5,
            'Животные/Питомцы': 2.2,
            'Другое': 1.0
        }

        base_er = base_er_by_category.get(category, 1.0)
        if subscribers:
            if subscribers > 100000:
                base_er *= 0.4
            elif subscribers > 50000:
                base_er *= 0.6
            elif subscribers > 10000:
                base_er *= 0.8
            elif subscribers < 1000:
                base_er *= 1.8
            elif subscribers < 5000:
                base_er *= 1.4

        if data.get('has_description') == 1:
            base_er *= 1.1
        if data.get('has_photo') == 1:
            base_er *= 1.05
        desc_length = data.get('description_length', 0)
        if desc_length > 200:
            base_er *= 1.1
        elif desc_length > 500:
            base_er *= 1.15

        metrics['estimated_er'] = round(base_er, 2)
        er = metrics['estimated_er']
        if er > 5:
            metrics['er_category'] = 'very_high'
        elif er > 3:
            metrics['er_category'] = 'high'
        elif er > 1.5:
            metrics['er_category'] = 'medium'
        elif er > 0.5:
            metrics['er_category'] = 'low'
        else:
            metrics['er_category'] = 'very_low'
        return metrics


_scraper = None

def get_scraper():
    global _scraper
    if _scraper is None:
        try:
            _scraper = MultiTokenTelegramScraper()
        except ValueError as e:
            print(f"Ошибка инициализации парсера: {e}")
            return None
    return _scraper

def parse_channel(channel_name: str) -> pd.DataFrame:
    scraper = get_scraper()
    if scraper is None:
        return pd.DataFrame()
    try:
        data = scraper.get_channel_data(channel_name)
        if data is None:
            return pd.DataFrame()
        ml_row = {
            'CHANNEL_NAME': data['CHANNEL_NAME'],
            'subscribers_count': data.get('subscribers_count', 0),
            'category': data.get('category', 'Другое'),
            'estimated_er': data.get('estimated_er', 0),
            'er_category': data.get('er_category', 'very_low'),
            'channel_size': data.get('channel_size', 'unknown'),
            'has_photo': data.get('has_photo', 0),
            'is_public': data.get('is_public', 0),
            'has_description': data.get('has_description', 0),
            'description_length': data.get('description_length', 0),
            'description_word_count': data.get('description_word_count', 0),
            'description_has_links': data.get('description_has_links', 0),
            'description_has_emails': data.get('description_has_emails', 0),
            'description_has_phone': data.get('description_has_phone', 0),
            'description_has_emoji': data.get('description_has_emoji', 0),
            'title_length': data.get('title_length', 0),
            'title_word_count': data.get('title_word_count', 0),
            'title_has_numbers': data.get('title_has_numbers', 0),
            'title_has_special_chars': data.get('title_has_special_chars', 0),
        }
        return pd.DataFrame([ml_row])
    except Exception as e:
        print(f"Ошибка при парсинге канала {channel_name}: {e}")
        return pd.DataFrame()