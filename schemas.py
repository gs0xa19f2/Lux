import re

from pydantic import BaseModel, Field, field_validator


class SearchQueryInput(BaseModel):
    query: str = Field(..., description="Поисковый запрос")

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("Поисковый запрос должен быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Поисковый запрос не может быть пустым.")
        if len(cleaned) < 2:
            raise ValueError("Поисковый запрос слишком короткий (минимум 2 символа).")
        if len(cleaned) > 150:
            raise ValueError("Поисковый запрос слишком длинный (максимум 150 символов).")
        if cleaned.lower() in ["null", "undefined", "none", "{query}", "[query]", "string"]:
            raise ValueError("Передан выдуманный или некорректный поисковый запрос.")
        return cleaned


class AddBookInput(BaseModel):
    book_id: str = Field(..., description="ID книги (uuid)")

    @field_validator("book_id")
    @classmethod
    def validate_book_id(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("ID книги должен быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("ID книги не может быть пустым.")
        if cleaned.lower() in ["null", "undefined", "none", "{book_id}", "[book_id]", "book_id", "uuid"]:
            raise ValueError("Передан выдуманный или пустой ID книги.")
        if not re.match(r"^[a-zA-Z0-9_-]{4,64}$", cleaned):
            raise ValueError("ID книги имеет неверный формат (должен содержать от 4 до 64 символов).")
        return cleaned


class SpoilerFreeRecapInput(BaseModel):
    book_title: str = Field(..., description="Название книги для рекапа")
    query: str = Field(default="", description="Конкретный вопрос по сюжету (опционально)")

    @field_validator("book_title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("Название книги должно быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Название книги не может быть пустым.")
        if len(cleaned) < 2:
            raise ValueError("Название книги слишком короткое.")
        if cleaned.lower() in ["null", "undefined", "none", "{book_title}"]:
            raise ValueError("Передано некорректное название книги.")
        return cleaned


class BookInsightsInput(BaseModel):
    book_title: str = Field(..., description="Название книги для поиска рецензий и отзывов")

    @field_validator("book_title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("Название книги должно быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Название книги не может быть пустым.")
        if len(cleaned) < 2:
            raise ValueError("Название книги слишком короткое.")
        if cleaned.lower() in ["null", "undefined", "none", "{book_title}"]:
            raise ValueError("Передано некорректное название книги.")
        return cleaned


class AuthorUniverseInput(BaseModel):
    author_name: str = Field(..., description="Имя автора или название серии книг")

    @field_validator("author_name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("Имя автора должно быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Имя автора не может быть пустым.")
        if len(cleaned) < 2:
            raise ValueError("Имя автора слишком короткое.")
        if cleaned.lower() in ["null", "undefined", "none", "{author_name}"]:
            raise ValueError("Передано некорректное имя автора.")
        return cleaned


class PopularTrendsInput(BaseModel):
    language: str = Field(default="ru", description="Язык популярных запросов ('ru', 'en')")


class BookshelfContentsInput(BaseModel):
    bookshelf_title: str = Field(..., description="Название книжной полки")

    @field_validator("bookshelf_title")
    @classmethod
    def validate_title(cls, v: str) -> str:
        if not isinstance(v, str):
            raise TypeError("Название полки должно быть строкой.")
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Название полки не может быть пустым.")
        return cleaned


class PersonalRecommendationInput(BaseModel):
    note: str = Field(default="", description="Дополнительные пожелания к рекомендации (опционально)")
