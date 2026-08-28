import pytest

from tools import (
    VERIFIED_BOOKS_CACHE,
    recommend_for_my_taste,
    search_and_fetch_candidates,
)
from vector_store import add_books_to_vector_db, search_similar_books


class TestVectorStoreSemantics:
    """Тестирование локальной ChromaDB и смыслового поиска по настроению."""

    def test_add_and_search_by_vibe(self, sample_diverse_books, clean_chroma_test_data):
        """
        Проверяет, что книга находится по эмоциональному описанию (вайбу)
        БЕЗ единого совпадения ключевых слов в названии.
        """
        added_count = add_books_to_vector_db(sample_diverse_books)
        assert added_count == len(sample_diverse_books)

        vibe_query = "Хочу что-то теплое, чтобы укутаться в плед и пить горячий какао"
        results = search_similar_books(vibe_query, top_k=2)

        assert len(results) > 0
        top_match = results[0]

        assert top_match["id"] == "test_book_1"
        assert "Уютная магия осени" in top_match["title"]
        assert top_match["similarity"] > 0.40, "Коэффициент косинусного сходства должен быть высоким"

    def test_search_dark_psychological_vibe(self, sample_diverse_books, clean_chroma_test_data):
        """Проверяет поиск по мрачному и экзистенциальному настроению."""
        add_books_to_vector_db(sample_diverse_books)

        vibe_query = "Тяжелая книга про одиночество, грусть и психологические переживания"
        results = search_similar_books(vibe_query, top_k=2)

        assert len(results) > 0
        top_match = results[0]

        assert top_match["id"] == "test_book_3"
        assert "Петербург" in top_match["title"]


class TestOrganicVectorRAG:
    """Тестирование гибридного поиска (ChromaDB + динамическая выгрузка из API)."""

    @pytest.mark.asyncio
    async def test_organic_rag_search_and_cache_registration(self, yandex_token):
        """
        Проверяет сквозной поиск: скачивание пула кандидатов, векторизацию,
        расчет similarity и регистрацию в Anti-Hallucination реестре.
        """
        query = "Мрачный триллер про расследование убийств"
        results = await search_and_fetch_candidates(query)

        assert isinstance(results, list), "RAG должен вернуть список найденных книг"
        assert len(results) > 0

        first_book = results[0]
        assert "id" in first_book
        assert "title" in first_book
        assert "similarity" in first_book
        assert isinstance(first_book["similarity"], float)

        book_title_clean = first_book["title"].lower().strip()
        assert book_title_clean in VERIFIED_BOOKS_CACHE


class TestUserTasteVector:
    """Тестирование персональных рекомендаций на основе читаемой библиотеки."""

    @pytest.mark.asyncio
    async def test_recommend_for_my_taste_excludes_currently_reading_books(self, yandex_token):
        """
        Персональные рекомендации не должны содержать книги,
        которые пользователь уже читает в данный момент.
        """
        res = await recommend_for_my_taste(note="только что-то захватывающее")

        assert isinstance(res, dict)
        if res.get("status") == "success":
            assert "user_favorite_books" in res
            assert "recommended_for_you" in res

            recs = res["recommended_for_you"]
            if isinstance(recs, list) and len(recs) > 0:
                rec_titles_lower = [b["title"].lower().strip() for b in recs]

                for user_book_str in res["user_favorite_books"]:
                    for rec_title in rec_titles_lower:
                        assert rec_title not in user_book_str.lower()
