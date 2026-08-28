import os
import re
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError
from yandex_book import YandexBookClientAsync

from api_cache import API_CACHE
from constants import CACHE_FILE
from guardrails import (
    VERIFIED_BOOKS_CACHE,
    extract_authors,
    extract_topics_and_tags,
    is_author_match,
    is_similar_title,
    register_in_verified_cache,
)
from progress_tracker import log_and_compute_progress_delta
from schemas import (
    AddBookInput,
    AuthorUniverseInput,
    BookInsightsInput,
    BookshelfContentsInput,
    PersonalRecommendationInput,
    PopularTrendsInput,
    SearchQueryInput,
    SpoilerFreeRecapInput,
)
from vector_store import add_books_to_vector_db, search_similar_books

load_dotenv()

TOKEN = os.getenv("YANDEX_BOOK_TOKEN")

_register_in_verified_cache = register_in_verified_cache


def _load_verified_cache() -> dict[str, str]:
    return VERIFIED_BOOKS_CACHE


__all__ = [
    "CACHE_FILE",
    "VERIFIED_BOOKS_CACHE",
    "_load_verified_cache",
    "_register_in_verified_cache",
    "add_book_to_library",
    "get_author_universe",
    "get_book_insights",
    "get_bookshelf_contents",
    "get_my_reading_context",
    "get_popular_trends",
    "get_reading_statistics",
    "get_spoiler_free_recap",
    "get_user_bookshelves",
    "recommend_for_my_taste",
    "search_and_fetch_candidates",
]


def _extract_dict(obj: Any) -> dict[str, Any]:
    """Безопасно преобразует объект в словарь для анализатора типов."""
    return obj if isinstance(obj, dict) else {}


def _extract_list(obj: Any) -> list[Any]:
    """Безопасно преобразует объект в список для анализатора типов."""
    return obj if isinstance(obj, list) else []


async def _safe_close(client: YandexBookClientAsync | None) -> None:
    """Безопасно закрывает сетевую сессию клиента без предупреждений анализатора."""
    if client is not None:
        req = getattr(client, "_request", None)
        if req is not None and hasattr(req, "close"):
            await req.close()


async def _raw_get(client: YandexBookClientAsync, endpoint: str) -> Any:
    """Выполняет прямой GET-запрос к низкоуровневому клиенту библиотеки."""
    req = getattr(client, "_request", None)
    if req is not None and hasattr(req, "get"):
        return await req.get(endpoint)
    return None


async def recommend_for_my_taste(note: str = "") -> dict[str, Any]:
    """Анализирует Вектор Вкусов Пользователя и выдает персональные рекомендации."""
    try:
        validated = PersonalRecommendationInput(note=note)
        clean_note = validated.note.strip()
    except ValidationError:
        clean_note = ""

    context = await get_my_reading_context()
    if isinstance(context, dict) and "error" in context:
        return context

    if not isinstance(context, list) or not context:
        return {"notice": "В вашей библиотеке пока нет книг для анализа вкуса. Добавьте хотя бы одну книгу!"}

    taste_items = []
    user_titles_lower = []
    for item in context:
        if isinstance(item, dict):
            t = str(item.get("title", ""))
            a = str(item.get("author", ""))
            if t:
                user_titles_lower.append(t.lower().strip())
                taste_items.append(f"'{t}' ({a})")

    composite_taste = "Пользователю нравятся: " + ", ".join(taste_items)
    composite_taste += ". Темы: философия, психология, экзистенциализм, человеческая природа, смысл жизни."
    if clean_note:
        composite_taste += f" Дополнительные пожелания: {clean_note}"

    matches = search_similar_books(composite_taste, top_k=8)
    recommendations = [
        b for b in matches if not any(is_similar_title(str(b.get("title", "")).lower(), ut) for ut in user_titles_lower)
    ]

    if len(recommendations) < 3:
        await fetch_and_enrich_candidates_pool("философия психология экзистенциализм", max_count=20)
        matches = search_similar_books(composite_taste, top_k=8)
        recommendations = [
            b
            for b in matches
            if not any(is_similar_title(str(b.get("title", "")).lower(), ut) for ut in user_titles_lower)
        ]

    for b in recommendations:
        register_in_verified_cache(str(b.get("title", "")), str(b.get("id", "")))
        register_in_verified_cache(str(b.get("author", "")), str(b.get("id", "")))

    return {
        "status": "success",
        "user_favorite_books": taste_items,
        "recommended_for_you": recommendations[:5]
        if recommendations
        else "Не удалось подобрать рекомендации под ваш вкус.",
    }


async def fetch_and_enrich_candidates_pool(query: str, max_count: int = 25) -> list[dict[str, Any]]:
    """Выгружает пул кандидатов из Яндекс-API и векторизует их в ChromaDB."""
    if not TOKEN:
        return []

    client = YandexBookClientAsync(TOKEN)
    all_candidates: list[dict[str, Any]] = []
    cursor = ""

    try:
        while len(all_candidates) < max_count:
            search_res = await client.search(query, cursor=cursor)
            if not isinstance(search_res, dict):
                break

            data_obj = _extract_dict(search_res.get("data"))
            search_data = _extract_dict(data_obj.get("search"))
            page = _extract_list(search_data.get("page"))
            new_cursor = str(search_data.get("cursor") or "")

            if not page:
                break

            for item in page:
                book_data = item.get("book", {}) if isinstance(item, dict) else getattr(item, "book", {})
                name = getattr(book_data, "name", None) or (
                    book_data.get("name") or book_data.get("title") if isinstance(book_data, dict) else "Без названия"
                )
                annotation = getattr(book_data, "annotation", None) or (
                    book_data.get("annotation") if isinstance(book_data, dict) else "Нет описания"
                )
                uuid = getattr(book_data, "uuid", None) or (
                    book_data.get("uuid") if isinstance(book_data, dict) else ""
                )
                authors = extract_authors(book_data)
                tags = extract_topics_and_tags(book_data)

                if uuid and name:
                    register_in_verified_cache(str(name), str(uuid))
                    register_in_verified_cache(str(authors), str(uuid))

                    all_candidates.append(
                        {
                            "id": str(uuid),
                            "title": str(name),
                            "author": str(authors),
                            "tags": str(tags),
                            "annotation": str(annotation) if annotation else "Нет описания",
                        }
                    )

            if not new_cursor or new_cursor == cursor:
                break
            cursor = new_cursor

        if all_candidates:
            add_books_to_vector_db(all_candidates)

        return all_candidates
    except Exception as e:
        print(f"⚠️ [Candidate Fetcher Error]: {e}")
        return all_candidates
    finally:
        await _safe_close(client)


async def search_and_fetch_candidates(query: str) -> Any:
    """Гибридный векторный поиск по локальной ChromaDB и каталогу Яндекса."""
    try:
        validated_input = SearchQueryInput(query=query)
        clean_query = validated_input.query
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'query': {'; '.join(errors)}"}

    local_vector_matches = search_similar_books(clean_query, top_k=5)
    high_quality_matches = [b for b in local_vector_matches if float(b.get("similarity", 0.0)) >= 0.45]

    if len(high_quality_matches) >= 3:
        for b in high_quality_matches:
            register_in_verified_cache(str(b.get("title", "")), str(b.get("id", "")))
            register_in_verified_cache(str(b.get("author", "")), str(b.get("id", "")))
        return high_quality_matches

    await fetch_and_enrich_candidates_pool(clean_query, max_count=25)
    final_vector_matches = search_similar_books(clean_query, top_k=5)

    for b in final_vector_matches:
        register_in_verified_cache(str(b.get("title", "")), str(b.get("id", "")))
        register_in_verified_cache(str(b.get("author", "")), str(b.get("id", "")))

    return final_vector_matches if final_vector_matches else "По вашему запросу ничего не найдено."


async def get_my_reading_context() -> Any:
    """Получает библиотеку пользователя с расчетом дельты прогресса."""
    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        library: Any = await client.get_my_library(limit=10)
        result = []
        cards: list[Any] = []
        if isinstance(library, list):
            cards = library
        elif isinstance(library, dict):
            cards = _extract_list(library.get("data"))

        for card in cards:
            book = getattr(card, "book", None) or (card.get("book", {}) if isinstance(card, dict) else {})
            title = getattr(book, "title", None) or (
                book.get("title") or book.get("name") if isinstance(book, dict) else "Без названия"
            )
            authors = extract_authors(book)
            state = getattr(card, "state", "читает") or (
                card.get("state", "читает") if isinstance(card, dict) else "читает"
            )
            uuid = getattr(book, "uuid", None) or (book.get("uuid") if isinstance(book, dict) else "")
            card_uuid = getattr(card, "uuid", None) or (card.get("uuid") if isinstance(card, dict) else "")

            raw_progress = getattr(card, "progress", None) or (card.get("progress") if isinstance(card, dict) else None)
            if raw_progress is None:
                raw_progress = getattr(card, "reading_progress", None) or (
                    card.get("reading_progress") if isinstance(card, dict) else None
                )

            if (raw_progress is None or raw_progress == 0) and card_uuid:
                try:
                    card_detail = await _raw_get(client, f"{client.base_url}/profile/library_cards/{card_uuid}")
                    if isinstance(card_detail, dict):
                        l_card = _extract_dict(card_detail.get("library_card"))
                        raw_progress = l_card.get("progress")
                except (KeyError, TypeError, AttributeError, ValueError):
                    pass

            if raw_progress is not None and isinstance(raw_progress, (int, float)):
                progress_str = f"{int(raw_progress * 100)}%" if 0 < raw_progress <= 1.0 else f"{int(raw_progress)}%"
            else:
                progress_str = "0%"

            register_in_verified_cache(str(title), str(uuid))
            register_in_verified_cache(str(authors), str(uuid))

            result.append(
                {
                    "title": str(title),
                    "author": str(authors),
                    "state": str(state),
                    "progress": progress_str,
                }
            )

        if result and isinstance(result, list):
            result = log_and_compute_progress_delta(result)

        return result if result else "Библиотека пуста."
    except Exception as e:
        return {"error": f"Ошибка при получении библиотеки: {e!s}"}
    finally:
        await _safe_close(client)


async def get_user_bookshelves() -> dict[str, Any]:
    """Получает список персональных книжных полок пользователя."""
    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        shelves_res: Any = await client.get_my_bookshelves(page=1, per_page=20)
        shelves_list = []
        items: list[Any] = []
        if isinstance(shelves_res, list):
            items = shelves_res
        elif isinstance(shelves_res, dict):
            items = _extract_list(shelves_res.get("data")) or _extract_list(shelves_res.get("bookshelves"))

        for shelf in items:
            title = getattr(shelf, "title", None) or (shelf.get("title") if isinstance(shelf, dict) else "Без названия")
            uuid = getattr(shelf, "uuid", None) or (shelf.get("uuid") if isinstance(shelf, dict) else "")
            books_count = getattr(shelf, "books_count", 0) or (
                shelf.get("books_count", 0) if isinstance(shelf, dict) else 0
            )
            posts_count = getattr(shelf, "posts_count", 0) or (
                shelf.get("posts_count", 0) if isinstance(shelf, dict) else 0
            )
            annotation = getattr(shelf, "annotation", "") or (
                shelf.get("annotation", "") if isinstance(shelf, dict) else ""
            )

            total_items = max(int(books_count or 0), int(posts_count or 0))
            if total_items == 0 and uuid:
                try:
                    detail = await _raw_get(client, f"{client.base_url}/bookshelves/{uuid}")
                    shelf_data = _extract_dict(detail.get("bookshelf") if isinstance(detail, dict) else {})
                    covers = _extract_list(shelf_data.get("resource_covers"))
                    b_cnt = shelf_data.get("books_count", 0)
                    p_cnt = shelf_data.get("posts_count", 0)
                    total_items = max(int(b_cnt or 0), int(p_cnt or 0), len(covers))
                except (KeyError, TypeError, AttributeError, ValueError):
                    pass

            register_in_verified_cache(str(title), str(uuid))
            shelves_list.append(
                {
                    "id": str(uuid),
                    "title": str(title),
                    "items_count": total_items,
                    "description": str(annotation)[:150] if annotation else "Без описания",
                }
            )

        return {
            "status": "success",
            "bookshelves": shelves_list if shelves_list else "У вас пока нет созданных книжных полок.",
        }
    except Exception as e:
        return {"error": f"Ошибка при получении книжных полок: {e!s}"}
    finally:
        await _safe_close(client)


async def get_bookshelf_contents(bookshelf_title: str) -> dict[str, Any]:
    """Получает список книг и аудиокниг на полке."""
    try:
        validated = BookshelfContentsInput(bookshelf_title=bookshelf_title)
        clean_title = validated.bookshelf_title
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'bookshelf_title': {'; '.join(errors)}"}

    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        shelves_res: Any = await client.get_my_bookshelves(page=1, per_page=20)
        items: list[Any] = []
        if isinstance(shelves_res, list):
            items = shelves_res
        elif isinstance(shelves_res, dict):
            items = _extract_list(shelves_res.get("data")) or _extract_list(shelves_res.get("bookshelves"))

        target_uuid, actual_title = None, clean_title
        for shelf in items:
            s_title = getattr(shelf, "title", "") or (shelf.get("title", "") if isinstance(shelf, dict) else "")
            s_uuid = getattr(shelf, "uuid", "") or (shelf.get("uuid", "") if isinstance(shelf, dict) else "")
            if is_similar_title(clean_title, str(s_title)):
                target_uuid, actual_title = str(s_uuid), str(s_title)
                break

        if not target_uuid:
            return {"notice": f"Полка с названием '{clean_title}' не найдена в вашем аккаунте."}

        register_in_verified_cache(str(actual_title), str(target_uuid))
        contents: list[dict[str, Any]] = []

        try:
            books: Any = await client.get_bookshelf_books(target_uuid)
            b_items: list[Any] = []
            if isinstance(books, list):
                b_items = books
            elif isinstance(books, dict):
                b_items = _extract_list(books.get("books"))

            for b in b_items:
                b_title = getattr(b, "title", None) or (b.get("title") or b.get("name") if isinstance(b, dict) else "")
                b_author = extract_authors(b)
                b_uuid = getattr(b, "uuid", None) or (b.get("uuid") if isinstance(b, dict) else "")
                b_ann = getattr(b, "annotation", None) or (b.get("annotation") if isinstance(b, dict) else "")
                if b_title:
                    contents.append(
                        {
                            "type": "книга",
                            "title": str(b_title),
                            "author": str(b_author),
                            "annotation": str(b_ann)[:250] + "..." if b_ann else "Описание отсутствует",
                        }
                    )
                    register_in_verified_cache(str(b_title), str(b_uuid))
                    register_in_verified_cache(str(b_author), str(b_uuid))
        except (KeyError, TypeError, AttributeError, ValueError):
            pass

        try:
            detail = await _raw_get(client, f"{client.base_url}/bookshelves/{target_uuid}")
            shelf_data = _extract_dict(detail.get("bookshelf") if isinstance(detail, dict) else {})
            covers = _extract_list(shelf_data.get("resource_covers"))
            for cover in covers:
                large_url = cover.get("large", "") or cover.get("small", "") if isinstance(cover, dict) else ""
                match = re.search(r"/([a-zA-Z0-9_-]+)-(?:large|small|ipad|thumb)", str(large_url))
                if match:
                    media_uuid = match.group(1)
                    try:
                        audio_info = await client.get_audiobook(media_uuid)
                        b_obj = (
                            audio_info.get("audiobook", {})
                            if isinstance(audio_info, dict)
                            else getattr(audio_info, "audiobook", audio_info)
                        )
                        a_title = getattr(b_obj, "title", None) or (
                            b_obj.get("title") or b_obj.get("name") if isinstance(b_obj, dict) else ""
                        )
                        a_author = extract_authors(b_obj)
                        a_ann = getattr(b_obj, "annotation", None) or (
                            b_obj.get("annotation") if isinstance(b_obj, dict) else ""
                        )
                        if a_title and not any(
                            str(c.get("title", "")).lower() == str(a_title).lower() for c in contents
                        ):
                            contents.append(
                                {
                                    "type": "аудиокнига",
                                    "title": str(a_title),
                                    "author": str(a_author),
                                    "annotation": str(a_ann)[:250] + "..." if a_ann else "Описание отсутствует",
                                }
                            )
                            register_in_verified_cache(str(a_title), str(media_uuid))
                            register_in_verified_cache(str(a_author), str(media_uuid))
                    except (KeyError, TypeError, AttributeError, ValueError):
                        pass
        except (KeyError, TypeError, AttributeError, ValueError):
            pass

        return {
            "status": "success",
            "bookshelf_title": str(actual_title),
            "contents": contents if contents else "Полка пуста.",
        }
    except Exception as e:
        return {"error": f"Ошибка при получении содержимого полки: {e!s}"}
    finally:
        await _safe_close(client)


async def get_reading_statistics() -> dict[str, Any]:
    """Получает статистику времени чтения пользователя из GraphQL."""
    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        stats_res = await client.get_reading_statistics()
        data_obj = _extract_dict(_extract_dict(stats_res).get("data"))
        user_data = _extract_dict(data_obj.get("user"))
        loyalty_obj = _extract_dict(user_data.get("loyalty"))
        loyalty_stats = _extract_dict(loyalty_obj.get("statistics"))

        today_raw = loyalty_stats.get("today_time", 0)
        today_raw_num = float(today_raw or 0)
        today_seconds = int(today_raw_num / 1000) if today_raw_num > 86400 else int(today_raw_num)
        today_minutes = round(today_seconds / 60, 1)
        today_hours = round(today_seconds / 3600, 2)
        days_per_month = int(loyalty_stats.get("days_per_month", 0) or 0)
        streak = int(loyalty_stats.get("streak", 0) or 0)
        streak_record = int(loyalty_stats.get("streak_record", 0) or 0)

        return {
            "status": "success",
            "today_seconds": today_seconds,
            "today_minutes": today_minutes,
            "today_hours": today_hours,
            "days_per_month": days_per_month,
            "streak_days": streak,
            "streak_record_days": streak_record,
            "summary": f"Сегодня пользователь читал/слушал книги {today_minutes} мин ({today_seconds} сек). Серия дней чтения: {streak} дн (личный рекорд: {streak_record} дн).",
        }
    except Exception as e:
        return {"error": f"Ошибка при получении статистики чтения: {e!s}"}
    finally:
        await _safe_close(client)


async def get_popular_trends(language: str = "ru") -> dict[str, Any]:
    """Получает популярные запросы и тренды читателей с TTL-кэшированием."""
    try:
        validated = PopularTrendsInput(language=language)
        clean_lang = validated.language.lower()
    except ValidationError:
        clean_lang = "ru"

    cache_key = f"trends:{clean_lang}"
    cached_res = API_CACHE.get(cache_key)
    if cached_res is not None and isinstance(cached_res, dict):
        return cached_res

    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        pop_res: Any = await client.get_popular_searches(language=clean_lang)
        searches_list: list[str] = []
        resources: list[Any] = []

        if isinstance(pop_res, dict):
            searches_obj = pop_res.get("popular_searches")
            if isinstance(searches_obj, dict):
                resources = _extract_list(searches_obj.get("resources"))
            elif isinstance(searches_obj, list):
                resources = searches_obj
            else:
                resources = _extract_list(pop_res.get("data"))
        elif isinstance(pop_res, list):
            resources = pop_res

        for item in resources[:10]:
            title = (
                item.get("title") or item.get("name") or item.get("text")
                if isinstance(item, dict)
                else getattr(item, "title", None)
            )
            if title and str(title).strip():
                clean_title = str(title).strip()
                searches_list.append(clean_title)
                register_in_verified_cache(clean_title, "popular_trend")

        result = {
            "status": "success",
            "popular_trends": searches_list if searches_list else ["В данный момент тренды обновляются."],
        }
        API_CACHE.set(cache_key, result, ttl_seconds=3600)
        return result
    except Exception as e:
        return {"error": f"Ошибка при получении популярных трендов: {e!s}"}
    finally:
        await _safe_close(client)


async def get_author_universe(author_name: str) -> dict[str, Any]:
    """Ищет другие книги конкретного автора или серии с TTL-кэшированием."""
    try:
        validated = AuthorUniverseInput(author_name=author_name)
        clean_author = validated.author_name
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'author_name': {'; '.join(errors)}"}

    cache_key = f"author:{clean_author.lower()}"
    cached_res = API_CACHE.get(cache_key)
    if cached_res is not None and isinstance(cached_res, dict):
        return cached_res

    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        search_res = await client.search(clean_author)
        data_obj = _extract_dict(_extract_dict(search_res).get("data"))
        search_data = _extract_dict(data_obj.get("search"))
        page = _extract_list(search_data.get("page"))
        all_candidates: list[dict[str, Any]] = []

        for item in page:
            book_data = item.get("book", {}) if isinstance(item, dict) else getattr(item, "book", {})
            name = getattr(book_data, "name", None) or (
                book_data.get("name") or book_data.get("title") if isinstance(book_data, dict) else "Без названия"
            )
            uuid = getattr(book_data, "uuid", None) or (book_data.get("uuid") if isinstance(book_data, dict) else "")
            authors = extract_authors(book_data)
            ann = getattr(book_data, "annotation", "") or (
                book_data.get("annotation", "") if isinstance(book_data, dict) else ""
            )
            all_candidates.append(
                {
                    "id": str(uuid),
                    "title": str(name),
                    "author": str(authors),
                    "annotation": str(ann)[:180] + "..." if ann else "Без описания",
                }
            )

        filtered_books = [b for b in all_candidates if is_author_match(clean_author, str(b.get("author", "")))]
        final_books = filtered_books if filtered_books else all_candidates[:6]

        for b in final_books:
            register_in_verified_cache(str(b.get("title", "")), str(b.get("id", "")))
            register_in_verified_cache(str(b.get("author", "")), str(b.get("id", "")))

        result = {
            "status": "success",
            "author_query": clean_author,
            "found_books": final_books if final_books else f"Книги автора '{clean_author}' не найдены.",
        }
        API_CACHE.set(cache_key, result, ttl_seconds=3600)
        return result
    except Exception as e:
        return {"error": f"Ошибка при поиске книг автора: {e!s}"}
    finally:
        await _safe_close(client)


async def get_spoiler_free_recap(book_title: str, query: str = "") -> dict[str, Any]:
    """Формирует антиспойлерную инструкцию для пересказа с учетом прогресса."""
    try:
        validated = SpoilerFreeRecapInput(book_title=book_title, query=query)
        clean_title, clean_query = validated.book_title, validated.query.strip()
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'book_title': {'; '.join(errors)}"}

    context = await get_my_reading_context()
    if isinstance(context, dict) and "error" in context:
        return context

    target_book = None
    if isinstance(context, list):
        for item in context:
            if isinstance(item, dict) and is_similar_title(clean_title, str(item.get("title", ""))):
                target_book = item
                break

    if target_book:
        progress = str(target_book.get("progress", "0%"))
        title = str(target_book.get("title", clean_title))
        author = str(target_book.get("author", "Неизвестный автор"))
        user_q_text = f" Вопрос пользователя: '{clean_query}'." if clean_query else ""
        recap_instruction = (
            f"Пользователь находится на отметке {progress} книги '{title}' ({author}).{user_q_text} "
            f"Отвечай ИСКЛЮЧИТЕЛЬНО по событиям и фактам, происходящим ДО отметки {progress}. "
            f"КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО разглашать сюжетные повороты, судьбы персонажей или развязку, происходящие ПОСЛЕ {progress}!"
        )
        return {
            "status": "found_in_library",
            "book_title": title,
            "author": author,
            "user_progress": progress,
            "recap_instruction": recap_instruction,
        }
    else:
        return {
            "status": "not_in_library",
            "book_title": clean_title,
            "notice": f"Книга '{clean_title}' не найдена в читаемой библиотеке пользователя. Вежливо попроси пользователя уточнить, на какой странице или главе он остановился, чтобы дать рекап без спойлеров!",
        }


async def get_book_insights(book_title: str) -> dict[str, Any]:
    """Получает отзывы и рецензии читателей на книгу."""
    try:
        validated = BookInsightsInput(book_title=book_title)
        clean_title = validated.book_title
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'book_title': {'; '.join(errors)}"}

    cache_key = f"insights:{clean_title.lower()}"
    cached_res = API_CACHE.get(cache_key)
    if cached_res is not None and isinstance(cached_res, dict):
        return cached_res

    candidates = await search_and_fetch_candidates(clean_title)
    if isinstance(candidates, dict) and ("error" in candidates or "guardrail_error" in candidates):
        return candidates
    if not isinstance(candidates, list) or not candidates:
        return {"notice": f"Книга '{clean_title}' не найдена в каталоге для получения рецензий."}

    target_candidate = candidates[0] if isinstance(candidates[0], dict) else {}
    book_id = str(target_candidate.get("id", ""))
    actual_title = str(target_candidate.get("title", clean_title))

    if not TOKEN or not book_id:
        return {"error": "Не удалось определить ID книги для запроса рецензий."}

    client = YandexBookClientAsync(TOKEN)
    try:
        impressions_res: Any = await client.get_book_impressions(book_id)
        reviews: list[str] = []
        items: list[Any] = []
        if isinstance(impressions_res, list):
            items = impressions_res
        elif isinstance(impressions_res, dict):
            items = _extract_list(impressions_res.get("impressions")) or _extract_list(impressions_res.get("data"))

        for imp in items[:3]:
            content = getattr(imp, "content", None) or (imp.get("content") if isinstance(imp, dict) else "")
            if content and len(str(content).strip()) > 10:
                reviews.append(str(content).strip()[:300] + "...")

        result = {
            "status": "success",
            "book_title": actual_title,
            "reviews": reviews if reviews else ["На эту книгу пока нет опубликованных рецензий."],
        }
        API_CACHE.set(cache_key, result, ttl_seconds=86400)
        return result
    except Exception as e:
        return {"error": f"Ошибка при получении рецензий: {e!s}"}
    finally:
        await _safe_close(client)


async def add_book_to_library(book_id: str) -> Any:
    """Добавляет книгу по её ID (uuid) в библиотеку пользователя."""
    try:
        validated_input = AddBookInput(book_id=book_id)
        clean_book_id = validated_input.book_id
    except ValidationError as e:
        errors = [err["msg"].replace("Value error, ", "") for err in e.errors()]
        return {"guardrail_error": f"Ошибка валидации аргумента 'book_id': {'; '.join(errors)}"}

    if not TOKEN:
        return {"error": "Токен YANDEX_BOOK_TOKEN не настроен в .env!"}

    client = YandexBookClientAsync(TOKEN)
    try:
        return await client.add_book(clean_book_id)
    except Exception as e:
        return {"error": f"Ошибка при добавлении книги: {e!s}"}
    finally:
        await _safe_close(client)
