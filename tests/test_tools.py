import pytest

from tools import (
    VERIFIED_BOOKS_CACHE,
    get_author_universe,
    get_book_insights,
    get_bookshelf_contents,
    get_my_reading_context,
    get_popular_trends,
    get_reading_statistics,
    get_spoiler_free_recap,
    get_user_bookshelves,
)


class TestReadingContextTools:
    """Тестирование получения читаемой библиотеки пользователя."""

    @pytest.mark.asyncio
    async def test_get_my_reading_context_structure(self, yandex_token):
        """Проверяет получение списка читаемых книг и формат прогресса."""
        res = await get_my_reading_context()

        if isinstance(res, list):
            assert len(res) > 0
            first_book = res[0]
            assert "title" in first_book
            assert "author" in first_book
            assert "progress" in first_book
            assert "%" in first_book["progress"]
        else:
            assert isinstance(res, str) or (isinstance(res, dict) and "error" not in res)


class TestSpoilerFreeRecapTool:
    """Тестирование генерации контекста для спойлер-фри пересказа."""

    @pytest.mark.asyncio
    async def test_recap_for_book_not_in_library(self, yandex_token):
        """Для книги не из библиотеки агент должен возвращать статус not_in_library."""
        res = await get_spoiler_free_recap("Гарри Поттер", "Кто такой Дамблдор?")

        assert isinstance(res, dict)
        assert res.get("status") == "not_in_library"
        assert "notice" in res
        assert "Гарри Поттер" in res.get("book_title")

    @pytest.mark.asyncio
    async def test_recap_instruction_contains_progress_constraint(self, yandex_token):
        """Если книга есть в библиотеке, инструкция должна содержать отсечку по %."""
        res = await get_spoiler_free_recap("Записки из подполья", "Кто такой Симонов?")

        assert isinstance(res, dict)
        if res.get("status") == "found_in_library":
            assert "user_progress" in res
            assert "recap_instruction" in res
            assert "КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО" in res["recap_instruction"]
            assert res["user_progress"] in res["recap_instruction"]


class TestReadingStatisticsTool:
    """Тестирование получения GraphQL-статистики чтения."""

    @pytest.mark.asyncio
    async def test_get_reading_statistics_returns_valid_metrics(self, yandex_token):
        """Проверяет корректный расчет минут, секунд и серии дней."""
        res = await get_reading_statistics()

        assert isinstance(res, dict)
        assert res.get("status") == "success"
        assert "today_minutes" in res
        assert "today_seconds" in res
        assert "streak_days" in res
        assert "streak_record_days" in res
        assert "summary" in res

        assert isinstance(res["today_minutes"], (int, float))
        assert isinstance(res["streak_days"], int)


class TestAuthorUniverseTool:
    """Тестирование поиска книг автора или серии."""

    @pytest.mark.asyncio
    async def test_get_author_universe_returns_books(self, yandex_token):
        """Проверяет поиск книг классического автора с большой библиографией."""
        res = await get_author_universe("Достоевский")

        assert isinstance(res, dict)
        assert res.get("status") == "success"
        assert res.get("author_query") == "Достоевский"

        found_books = res.get("found_books", [])
        assert isinstance(found_books, list)
        assert len(found_books) > 0

        book = found_books[0]
        assert "title" in book
        assert "author" in book
        assert "id" in book

        assert book["title"].lower().strip() in VERIFIED_BOOKS_CACHE


class TestPopularTrendsTool:
    """Тестирование получения трендов читателей Яндекс Книг."""

    @pytest.mark.asyncio
    async def test_get_popular_trends_returns_list(self, yandex_token):
        """Проверяет выгрузку поисковых трендов."""
        res = await get_popular_trends(language="ru")

        assert isinstance(res, dict)
        assert res.get("status") == "success"
        trends = res.get("popular_trends", [])
        assert isinstance(trends, list)
        assert len(trends) > 0
        assert isinstance(trends[0], str)


class TestBookshelvesTools:
    """Тестирование списков полок и содержимого конкретной полки."""

    @pytest.mark.asyncio
    async def test_get_user_bookshelves_structure(self, yandex_token):
        """Проверяет получение списка пользовательских полок."""
        res = await get_user_bookshelves()

        assert isinstance(res, dict)
        assert res.get("status") == "success"
        assert "bookshelves" in res

        shelves = res["bookshelves"]
        if isinstance(shelves, list) and len(shelves) > 0:
            shelf = shelves[0]
            assert "id" in shelf
            assert "title" in shelf
            assert "items_count" in shelf

    @pytest.mark.asyncio
    async def test_get_bookshelf_contents_non_existing(self, yandex_token):
        """Для несуществующей полки должен возвращаться понятный notice."""
        res = await get_bookshelf_contents("Несуществующая полка 12345")

        assert isinstance(res, dict)
        assert "notice" in res
        assert "не найдена" in res["notice"].lower()


class TestBookInsightsTool:
    """Тестирование получения читательских рецензий и мнений."""

    @pytest.mark.asyncio
    async def test_get_book_insights_for_popular_book(self, yandex_token):
        """Проверяет получение рецензий для известной книги."""
        res = await get_book_insights("Записки из подполья")

        assert isinstance(res, dict)
        assert res.get("status") == "success"
        assert "book_title" in res
        assert "reviews" in res
        assert isinstance(res["reviews"], list)
        assert len(res["reviews"]) > 0
