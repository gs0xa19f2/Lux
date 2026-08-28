import asyncio
import os
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

_CHROMA_CLIENT = None
_COLLECTION = None
_EMBEDDER = None

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "chroma_db")


def get_embedder():
    """Инициализирует и возвращает модель эмбеддингов."""
    global _EMBEDDER
    if _EMBEDDER is None:
        print(f"[VectorStore]: Загружаем модель эмбеддингов '{MODEL_NAME}'...")
        _EMBEDDER = SentenceTransformer(MODEL_NAME)
    return _EMBEDDER


def get_vector_collection():
    """Инициализирует локальную ChromaDB и возвращает коллекцию 'lux_books_cache'."""
    global _CHROMA_CLIENT, _COLLECTION
    if _COLLECTION is None:
        _CHROMA_CLIENT = chromadb.PersistentClient(path=DB_PATH)
        _COLLECTION = _CHROMA_CLIENT.get_or_create_collection(name="lux_books_cache", metadata={"hnsw:space": "cosine"})
    return _COLLECTION


def add_books_to_vector_db(books_data: list) -> int:
    """Сохраняет и векторизует массив книг с тегами в ChromaDB."""
    if not books_data or not isinstance(books_data, list):
        return 0

    collection = get_vector_collection()
    embedder = get_embedder()

    ids = []
    documents = []
    metadatas = []

    for book in books_data:
        if not isinstance(book, dict):
            continue

        book_id = book.get("id")
        if not book_id:
            continue

        title = book.get("title") or "Без названия"
        author = book.get("author") or "Неизвестный автор"
        tags = book.get("tags") or "Общая литература"
        annotation = book.get("annotation") or ""
        reviews = book.get("reviews") or []

        # Формируем строку отзывов
        reviews_str = ""
        if isinstance(reviews, list) and reviews:
            reviews_str = " ".join(str(r) for r in reviews[:2])
        elif isinstance(reviews, str):
            reviews_str = reviews

        text_to_embed = f"Название: {title}. Автор: {author}. Теги и вайб: {tags}. Описание: {annotation}"
        if reviews_str and len(reviews_str) > 10:
            text_to_embed += f" Отзывы читателей: {reviews_str}"

        ids.append(str(book_id))
        documents.append(text_to_embed)
        metadatas.append(
            {
                "title": str(title),
                "author": str(author),
                "tags": str(tags),
                "annotation": str(annotation)[:300],
            }
        )

    if not ids:
        return 0

    vectors = embedder.encode(documents, show_progress_bar=False).tolist()

    collection.upsert(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)
    return len(ids)


def search_similar_books(query_text: str, top_k: int = 5) -> list:
    """Выполняет семантический косинусный поиск по ChromaDB."""
    collection = get_vector_collection()
    if collection.count() == 0:
        return []

    embedder = get_embedder()
    query_vector = embedder.encode([query_text], show_progress_bar=False).tolist()

    results = collection.query(query_embeddings=query_vector, n_results=min(top_k, collection.count()))

    candidates = []
    if results and "ids" in results and results["ids"]:
        raw_ids = results.get("ids")
        ids_list = raw_ids[0] if raw_ids else []

        raw_metadatas = results.get("metadatas")
        metadatas_list = raw_metadatas[0] if raw_metadatas else []

        raw_distances = results.get("distances")
        distances_list = raw_distances[0] if raw_distances else []

        for i in range(len(ids_list)):
            meta = metadatas_list[i] if i < len(metadatas_list) and isinstance(metadatas_list[i], dict) else {}
            dist = float(distances_list[i]) if i < len(distances_list) and distances_list[i] is not None else 1.0
            similarity = round(1.0 - dist, 3)

            candidates.append(
                {
                    "id": str(ids_list[i]),
                    "title": str(meta.get("title", "Без названия")),
                    "author": str(meta.get("author", "Неизвестный автор")),
                    "tags": str(meta.get("tags", "Общая литература")),
                    "annotation": str(meta.get("annotation", "")),
                    "similarity": similarity,
                }
            )

    return candidates


async def async_search_similar_books(query_text: str, top_k: int = 5) -> list:
    """Неблокирующий асинхронный семантический поиск."""
    return await asyncio.to_thread(search_similar_books, query_text, top_k)
