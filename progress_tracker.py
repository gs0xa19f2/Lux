import json
import os
from datetime import UTC, datetime
from typing import Any

from constants import HISTORY_FILE


def _load_history() -> list[dict[str, Any]]:
    """Загружает журнал хронологии прогресса с диска."""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []
    return []


def _save_history(history: list[dict[str, Any]]) -> None:
    """Сохраняет историю прогресса на диск."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except (OSError, TypeError):
        pass


def log_and_compute_progress_delta(current_books: list[Any]) -> list[Any]:
    """
    1. Записывает снимок текущего прогресса с отметкой времени.
    2. Вычисляет динамику (прирост в %) по сравнению с предыдущим значением.
    """
    if not current_books or not isinstance(current_books, list):
        return current_books

    history = _load_history()
    now_str = datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M")

    last_progress_map: dict[str, int] = {}
    for entry in reversed(history):
        if isinstance(entry, dict):
            title = str(entry.get("title") or "")
            progress_val = entry.get("progress_pct", 0)
            if title and title not in last_progress_map:
                try:
                    last_progress_map[title] = int(progress_val)
                except (ValueError, TypeError):
                    last_progress_map[title] = 0

    updated_books = []
    new_entries = []

    for book in current_books:
        if not isinstance(book, dict):
            updated_books.append(book)
            continue

        title = str(book.get("title", ""))
        progress_str = str(book.get("progress", "0%"))

        try:
            pct = int(progress_str.replace("%", "").strip())
        except ValueError:
            pct = 0

        prev_pct = last_progress_map.get(title)
        delta_str = ""

        if isinstance(prev_pct, int) and pct > prev_pct:
            delta = pct - prev_pct
            delta_str = f" (+{delta}% прирост за последнее время)"

        new_entries.append({"timestamp": now_str, "title": title, "progress_pct": pct})

        book_copy = dict(book)
        if delta_str:
            book_copy["progress_delta"] = delta_str
            book_copy["progress"] = f"{progress_str}{delta_str}"

        updated_books.append(book_copy)

    if new_entries:
        history.extend(new_entries)
        _save_history(history[-100:])

    return updated_books
