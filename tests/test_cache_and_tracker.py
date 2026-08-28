import os
import time

import pytest

from api_cache import TTLCache
from progress_tracker import log_and_compute_progress_delta
from tools import (
    CACHE_FILE,
    _load_verified_cache,
    _register_in_verified_cache,
    get_popular_trends,
)


class TestTTLCache:
    """Тестирование хранения данных в памяти с ограничением по времени жизни."""

    def test_ttl_cache_set_and_get(self):
        """Проверяет сохранение и мгновенное чтение из кэша."""
        cache = TTLCache()
        cache.set("key_1", {"data": "test_payload"}, ttl_seconds=10)

        val = cache.get("key_1")
        assert val is not None
        assert val["data"] == "test_payload"

    def test_ttl_cache_expiration(self):
        """Проверяет автоматическое удаление данных по истечении TTL."""
        cache = TTLCache()
        cache.set("temporary_key", "temp_value", ttl_seconds=1)
        assert cache.get("temporary_key") == "temp_value"

        time.sleep(1.05)
        assert cache.get("temporary_key") is None

    @pytest.mark.asyncio
    async def test_tool_utilizes_ttl_cache_for_zero_latency(self, yandex_token: str):
        """
        Проверяет, что повторный вызов инструмента get_popular_trends
        отрабатывает моментально из TTL-кэша без повторного сетевого запроса.
        """
        t0 = time.time()
        res1 = await get_popular_trends()
        t1 = time.time() - t0

        t0 = time.time()
        res2 = await get_popular_trends()
        t2 = time.time() - t0

        assert res1 == res2
        assert t2 < t1, "Повторный вызов из кэша должен быть быстрее сетевого"
        assert t2 < 0.05, "Ответ из TTL-кэша должен возвращаться быстрее 50 мс"


class TestVerifiedCachePersistence:
    """Тестирование персистентности проверенных названий книг на диске."""

    def test_cache_file_created_and_reloaded(self):
        """Проверяет запись в файл verified_books.json и чтение при перезапуске."""
        test_title = "Тестовая Книга Дракона"
        test_uuid = "uuid_dragon_123"

        _register_in_verified_cache(test_title, test_uuid)

        assert os.path.exists(CACHE_FILE), "Файл verified_books.json должен существовать"

        disk_cache = _load_verified_cache()
        clean_key = test_title.lower().strip()

        assert clean_key in disk_cache
        assert disk_cache[clean_key] == test_uuid


class TestProgressTrackerDynamics:
    """Тестирование вычисления дельты прогресса и ведения хронологии."""

    def test_compute_progress_growth_delta(self):
        """
        Проверяет расчет прироста процентов при увеличении прогресса книги:
        было 20% -> стало 35% -> формируется метка (+15% прирост).
        """
        book_title = "Экспериментальная повесть"

        initial_payload = [{"title": book_title, "progress": "20%", "state": "reading"}]
        res1 = log_and_compute_progress_delta(initial_payload)
        assert res1[0]["progress"] == "20%"

        updated_payload = [{"title": book_title, "progress": "35%", "state": "reading"}]
        res2 = log_and_compute_progress_delta(updated_payload)

        updated_book = res2[0]
        assert "progress_delta" in updated_book
        assert "+15%" in updated_book["progress_delta"]
        assert "+15% прирост" in updated_book["progress"]

    def test_no_delta_when_progress_unchanged(self):
        """Если прогресс не изменился, дельта не должна добавляться."""
        book_title = "Статичная книга"

        log_and_compute_progress_delta([{"title": book_title, "progress": "50%"}])

        res = log_and_compute_progress_delta([{"title": book_title, "progress": "50%"}])

        assert "progress_delta" not in res[0]
        assert res[0]["progress"] == "50%"
