import sys
from pathlib import Path

from vector_store import get_vector_collection

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def inspect_chroma() -> None:
    collection = get_vector_collection()
    total_count = collection.count()

    print("=" * 60)
    print("ИНСПЕКЦИЯ CHROMADB (lux_books_cache)")
    print(f"Всего векторизованных книг в базе: {total_count}")
    print("=" * 60 + "\n")

    if total_count == 0:
        print("База ChromaDB пока пуста.")
        return
    data = collection.get(include=["documents", "metadatas"])

    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    for i in range(len(ids)):
        print(f"ЗАПИСЬ #{i + 1} [ID: {ids[i]}]")
        print(f"Метаданные (Payload): {metadatas[i]}")
        print("Текст, по которому посчитан вектор bge-m3:")
        print(f'   "{documents[i]}"')
        print("-" * 60)


if __name__ == "__main__":
    inspect_chroma()
