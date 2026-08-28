import sys
from pathlib import Path

from vector_store import get_vector_collection

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def reset_chroma() -> None:
    print("Очищаем старые записи из ChromaDB...")
    collection = get_vector_collection()

    data = collection.get()
    all_ids = data.get("ids") or []

    if all_ids:
        collection.delete(ids=all_ids)
        print(f"Успешно удалено старых записей: {len(all_ids)}")
    else:
        print("База ChromaDB и так пуста.")


if __name__ == "__main__":
    reset_chroma()
