import json
import os
import re
from typing import Any

from constants import CACHE_FILE, MOOD_KEYWORDS, SYSTEM_NOISE_TAGS


def is_similar_title(t1: str, t2: str) -> bool:
    """
    Сравнивает названия книг с учетом падежей по корням слов (стемам).
    Исключает ложные срабатывания по одиночным общим словам.
    """
    t1_clean = t1.strip().lower()
    t2_clean = t2.strip().lower()
    if t1_clean == t2_clean or t1_clean in t2_clean or t2_clean in t1_clean:
        return True

    words1 = {w[:4] for w in re.findall(r"\w+", t1_clean) if len(w) > 3}
    words2 = {w[:4] for w in re.findall(r"\w+", t2_clean) if len(w) > 3}
    if not words1 or not words2:
        return False

    intersection = words1 & words2
    # Для названий из 1-2 слов требуем 100% совпадения корней,
    # для 3+ слов требуем совпадения минимум 2 слов и не менее половины фразы
    min_required = len(words1) if len(words1) <= 2 else max(2, (len(words1) + 1) // 2)
    return len(intersection) >= min_required


def is_author_match(search_author: str, book_authors: str) -> bool:
    """Проверяет, является ли запрашиваемый автор реальным автором книги."""
    if not book_authors or book_authors == "Автор не указан":
        return False
    search_words = {w[:4].lower() for w in re.findall(r"\w+", search_author) if len(w) > 3}
    author_words = {w[:4].lower() for w in re.findall(r"\w+", book_authors) if len(w) > 3}
    return bool(search_words and author_words and (search_words & author_words))


def extract_authors(book_obj: Any) -> str:
    """Универсальное извлечение имен авторов из книги или аудиокниги."""
    author_names = []
    candidates_list = []

    objs = getattr(book_obj, "authors_objects", None)
    if objs is None and isinstance(book_obj, dict):
        objs = book_obj.get("authors_objects")
    if isinstance(objs, list) and objs:
        candidates_list.extend(objs)

    auths = getattr(book_obj, "authors", None)
    if auths is None and isinstance(book_obj, dict):
        auths = book_obj.get("authors")

    if isinstance(auths, str) and auths.strip():
        return auths.strip()
    elif isinstance(auths, list) and auths:
        candidates_list.extend(auths)

    for a in candidates_list:
        name = getattr(a, "name", None) or (a.get("name") if isinstance(a, dict) else str(a))
        if name and str(name).strip() and str(name).strip() not in author_names:
            author_names.append(str(name).strip())

    return ", ".join(author_names) if author_names else "Автор не указан"


def extract_topics_and_tags(book_obj: Any) -> str:
    """Извлекает жанры, отфильтровывает технический шум и генерирует теги настроения."""
    topics = getattr(book_obj, "topics", None) or (book_obj.get("topics", []) if isinstance(book_obj, dict) else [])
    clean_genres = []
    if isinstance(topics, list):
        for t in topics:
            name = (
                getattr(t, "title", None)
                or getattr(t, "name", None)
                or (t.get("title") or t.get("name") if isinstance(t, dict) else "")
            )
            if name and str(name).strip().lower() not in SYSTEM_NOISE_TAGS:
                clean_genres.append(str(name).strip())

    annotation = getattr(book_obj, "annotation", "") or (
        book_obj.get("annotation", "") if isinstance(book_obj, dict) else ""
    )
    found_vibes = []
    ann_lower = str(annotation).lower()

    for kw, vibe_label in MOOD_KEYWORDS.items():
        if kw in ann_lower and vibe_label not in found_vibes:
            found_vibes.append(vibe_label)

    all_tags = clean_genres + found_vibes
    return ", ".join(all_tags) if all_tags else "Общая литература"


def load_verified_cache() -> dict[str, str]:
    """Загружает сохраненный кэш верифицированных книг с диска."""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def save_verified_cache() -> None:
    """Сохраняет текущий кэш верифицированных книг на диск."""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(VERIFIED_BOOKS_CACHE, f, ensure_ascii=False, indent=2)
    except (OSError, TypeError):
        pass


VERIFIED_BOOKS_CACHE: dict[str, str] = load_verified_cache()


def register_in_verified_cache(title_or_author: str, uuid: str) -> None:
    """Регистрирует реальное название/автора книги из API в проверенном кэше."""
    if not title_or_author or not str(title_or_author).strip():
        return
    key = str(title_or_author).lower().strip()
    if key and key != "автор не указан":
        VERIFIED_BOOKS_CACHE[key] = uuid
        save_verified_cache()


def verify_recommended_books(llm_response_text: str) -> tuple[bool, list[str]]:
    """🛡️ Anti-Hallucination Guardrail: проверка цитат модели по реестру верификации."""
    if not VERIFIED_BOOKS_CACHE:
        return True, []

    mentioned_titles = re.findall(r'[«"“](.*?)[»"”]', llm_response_text)
    hallucinated_titles = []
    verified_lower_keys = list(VERIFIED_BOOKS_CACHE.keys())

    for title in mentioned_titles:
        clean_title = title.strip().lower()
        if len(clean_title) > 3:
            is_valid = any(is_similar_title(clean_title, verified_key) for verified_key in verified_lower_keys)
            if not is_valid:
                hallucinated_titles.append(title)

    return len(hallucinated_titles) == 0, hallucinated_titles
