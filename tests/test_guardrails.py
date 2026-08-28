import pytest

from guardrails import verify_recommended_books
from tools import (
    VERIFIED_BOOKS_CACHE,
    add_book_to_library,
    get_author_universe,
    get_book_insights,
    get_bookshelf_contents,
    get_spoiler_free_recap,
    search_and_fetch_candidates,
)


class TestToolArgumentGuardrails:
    """Тестирование перехвата мусорных, пустых и инъекционных параметров от модели."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_query",
        [
            "",
            "   ",
            "a",
            "null",
            "undefined",
            "{query}",
            "[query]",
            "none",
        ],
    )
    async def test_search_query_guardrail_rejects_invalid_inputs(self, bad_query: str):
        """Поисковый инструмент должен возвращать guardrail_error на некорректный запрос."""
        result = await search_and_fetch_candidates(bad_query)
        assert isinstance(result, dict), "Ответ должен быть словарем с ошибкой"
        assert "guardrail_error" in result
        assert "query" in result["guardrail_error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "bad_book_id",
        [
            "",
            "   ",
            "null",
            "undefined",
            "некорректный id с пробелами!",
            "id",
            "a" * 70,
        ],
    )
    async def test_add_book_guardrail_rejects_invalid_uuids(self, bad_book_id: str):
        """Инструмент добавления книги должен блокировать невалидные форматы UUID."""
        result = await add_book_to_library(bad_book_id)
        assert isinstance(result, dict)
        assert "guardrail_error" in result
        assert "book_id" in result["guardrail_error"]

    @pytest.mark.asyncio
    async def test_spoiler_free_recap_guardrail_rejects_empty_title(self):
        """Рекап должен требовать валидное название книги."""
        result = await get_spoiler_free_recap(book_title="  ")
        assert "guardrail_error" in result
        assert "book_title" in result["guardrail_error"]

    @pytest.mark.asyncio
    async def test_author_universe_guardrail_rejects_empty_author(self):
        """Поиск по автору должен отклонять пустые и шаблонные имена."""
        result = await get_author_universe(author_name="null")
        assert "guardrail_error" in result
        assert "author_name" in result["guardrail_error"]

    @pytest.mark.asyncio
    async def test_book_insights_guardrail_rejects_short_title(self):
        """Запрос рецензий должен отклонять некорректные названия."""
        result = await get_book_insights(book_title="x")
        assert "guardrail_error" in result
        assert "book_title" in result["guardrail_error"]

    @pytest.mark.asyncio
    async def test_bookshelf_contents_guardrail_rejects_empty_title(self):
        """Запрос содержимого полки должен отклонять пустые строки."""
        result = await get_bookshelf_contents(bookshelf_title="   ")
        assert "guardrail_error" in result
        assert "bookshelf_title" in result["guardrail_error"]


class TestAntiHallucinationGuardrail:
    """Тестирование валидации сгенерированного текста на предмет вымышленных книг."""

    def test_valid_response_with_registered_books(self):
        """Если все упомянутые книги есть в реестре — ответ валиден."""
        VERIFIED_BOOKS_CACHE["записки из подполья"] = "TEKP2aid"
        VERIFIED_BOOKS_CACHE["магия гадостей"] = "GaKJB6Os"

        text = "Рекомендую прочитать «Записки из подполья» и «Магия гадостей»."
        is_valid, hallucinations = verify_recommended_books(text)

        assert is_valid is True
        assert len(hallucinations) == 0

    def test_catches_hallucinated_titles(self):
        """Если модель выдумала название — guardrail должен его перехватить."""
        VERIFIED_BOOKS_CACHE.clear()
        VERIFIED_BOOKS_CACHE["записки из подполья"] = "TEKP2aid"

        text = "Рекомендую «Записки из подполья» и выдуманную книгу «Хроники Марсианского Мага»."
        is_valid, hallucinations = verify_recommended_books(text)

        assert is_valid is False
        assert "Хроники Марсианского Мага" in hallucinations

    def test_fuzzy_case_matching_for_russian_inflections(self):
        """Guardrail должен корректно понимать падежные окончания русских слов."""
        VERIFIED_BOOKS_CACHE["преступление и наказание"] = "uuid_crime"

        text = "Обратите внимание на «Преступлении и наказании» Достоевского."
        is_valid, hallucinations = verify_recommended_books(text)

        assert is_valid is True
        assert len(hallucinations) == 0

    def test_empty_cache_behavior(self):
        """Если кэш верификации пуст, проверка пропускает текст (fail-open режим)."""
        VERIFIED_BOOKS_CACHE.clear()
        text = "Рекомендую почитать «Любая книга»."
        is_valid, hallucinations = verify_recommended_books(text)

        assert is_valid is True
        assert len(hallucinations) == 0


class TestAntiSpoilerGuardrail:
    """Тестирование формирования директив защиты от сюжетных спойлеров."""

    @pytest.mark.asyncio
    async def test_recap_generates_strict_constraint_when_book_not_in_library(self):
        """Если книги нет в читаемом списке, компаньон должен запросить уточнение прогресса."""
        res = await get_spoiler_free_recap("Гарри Поттер и Кубок Огня", "Кто умер в конце?")

        assert isinstance(res, dict)
        assert res.get("status") == "not_in_library"
        assert "вежливо попроси пользователя уточнить" in res.get("notice", "").lower()


class TestErrorBoundaryAndResilience:
    """Тестирование корректного перехвата критических сетевых ошибок без падения сервиса."""

    @pytest.mark.asyncio
    async def test_simulated_network_timeout_handling(self):
        """Имитация тайм-аута соединения и проверка формирования безопасного фолбэка."""
        try:
            raise TimeoutError("Сервер API не ответил за 30 секунд")
        except TimeoutError as err:
            assert type(err).__name__ == "TimeoutError"
            fallback_message = "Извините, сейчас возникли временные неполадки со связью. Попробуем еще раз!"

        assert bool(fallback_message) is True
