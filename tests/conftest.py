import asyncio
import os
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv
from yandex_book import YandexBookClientAsync

import tools
from api_cache import API_CACHE
from vector_store import get_vector_collection

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(Path(PROJECT_ROOT) / ".env")


@pytest.fixture(scope="session")
def event_loop():
    """Создает единый Event Loop на всю тестовую сессию (совместимо с Python 3.14+)."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def yandex_token() -> str:
    """Возвращает токен Яндекс Книг или пропускает тест, если токен не задан."""
    token = os.getenv("YANDEX_BOOK_TOKEN")
    if not token:
        pytest.skip("⚠️ YANDEX_BOOK_TOKEN не задан в .env — пропускаем интеграционный тест")
    return token


@pytest.fixture
async def yandex_client(
    yandex_token: str,
) -> AsyncGenerator[YandexBookClientAsync, None]:
    """
    Предоставляет асинхронный клиент YandexBookClientAsync
    с гарантированным безопасным закрытием сетевого соединения после теста.
    """
    client = YandexBookClientAsync(yandex_token)
    yield client
    req = getattr(client, "_request", None)
    if req is not None and hasattr(req, "close"):
        await req.close()


@pytest.fixture(autouse=True)
def isolate_verified_books_cache():
    """
    Автоматическая изоляция VERIFIED_BOOKS_CACHE:
    Сохраняет снимок кэша перед тестом и восстанавливает его после,
    предотвращая загрязнение памяти между тестами.
    """
    original_cache = dict(tools.VERIFIED_BOOKS_CACHE)
    yield
    tools.VERIFIED_BOOKS_CACHE.clear()
    tools.VERIFIED_BOOKS_CACHE.update(original_cache)


@pytest.fixture(autouse=True)
def isolate_api_ttl_cache():
    """
    Автоматическая очистка оперативного TTLCache перед каждым тестом
    для обеспечения детерминированности проверок скорости/кэширования.
    """
    API_CACHE.clear()
    yield
    API_CACHE.clear()


@pytest.fixture
def clean_chroma_test_data():
    """
    Фикстура-клинер для векторных тестов:
    Автоматически удаляет временные ID из локальной ChromaDB после завершения теста.
    """
    yield
    test_ids_to_remove = [
        "test_book_1",
        "test_book_2",
        "test_book_3",
        "uuid_12345",
        "test_dragons",
    ]
    try:
        collection = get_vector_collection()
        existing_ids = collection.get()["ids"]
        ids_to_del = [b_id for b_id in test_ids_to_remove if b_id in existing_ids]
        if ids_to_del:
            collection.delete(ids=ids_to_del)
    except (KeyError, ValueError, TypeError, AttributeError):
        pass


@pytest.fixture
def sample_diverse_books() -> list[dict[str, Any]]:
    """
    Набор из 3 тестовых книг с контрастным настроением и жанрами
    для проверки семантического поиска и Вектора Вкусов.
    """
    return [
        {
            "id": "test_book_1",
            "title": "Уютная магия осени",
            "author": "Анна Затишная",
            "tags": "Уютное, Сказочное, Осеннее, Фэнтези",
            "annotation": "Уютное осеннее фэнтези про волшебный домик в лесу, горячий какао и теплые пледы.",
            "reviews": [
                "Идеальная книга для дождливого вечера в сентябре!",
                "Очень теплая атмосфера.",
            ],
        },
        {
            "id": "test_book_2",
            "title": "Галактический крейсер",
            "author": "Иван Космосов",
            "tags": "Динамичное, Экшен, Фантастика",
            "annotation": "Боевая космическая фантастика о битвах между инопланетными расами и роботами.",
            "reviews": ["Динамично, много драйва и космических сражений."],
        },
        {
            "id": "test_book_3",
            "title": "Мрачный Петербург Достоевского",
            "author": "Петр Философов",
            "tags": "Мрачное, Психологическое, Экзистенциальное, Драма",
            "annotation": "Психологический исследовательский роман о тяжелой судьбе одиноких людей в мегаполисе.",
            "reviews": ["Тяжелая книга про экзистенциальное одиночество и грусть."],
        },
    ]


@pytest.fixture
def sample_user_reading_library() -> list[dict[str, str]]:
    """Имитация читаемой библиотеки пользователя с разными состояниями прогресса."""
    return [
        {
            "title": "Записки из подполья",
            "author": "Федор Достоевский",
            "state": "reading",
            "progress": "42%",
        },
        {
            "title": "Мастер и Маргарита",
            "author": "Михаил Булгаков",
            "state": "finished",
            "progress": "100%",
        },
    ]
