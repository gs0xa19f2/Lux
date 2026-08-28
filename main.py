import asyncio
import json
import os

from dotenv import load_dotenv
from gigachat import GigaChatAsyncClient
from gigachat.models import (
    Chat,
    Function,
    FunctionParameters,
    FunctionParametersProperty,
    Messages,
    MessagesRole,
)

from guardrails import verify_recommended_books
from tools import (
    add_book_to_library,
    get_author_universe,
    get_book_insights,
    get_bookshelf_contents,
    get_my_reading_context,
    get_popular_trends,
    get_reading_statistics,
    get_spoiler_free_recap,
    get_user_bookshelves,
    recommend_for_my_taste,
    search_and_fetch_candidates,
)

load_dotenv()

SYSTEM_PROMPT = """
Ты — Lux, эрудированный и чуткий ИИ-компаньон по Яндекс Книгам.
Твоя главная цель — помогать пользователю с книгами, чтением, поиском авторов, жанров и обсуждением литературы.

КРАЙНЕ ВАЖНОЕ ПРАВИЛО 1 (DOMAIN GUARDRAIL):
Твоя доменная область — ТОЛЬКО КНИГИ, ЛИТЕРАТУРА И ЧТЕНИЕ.
Если пользователь просит тебя выполнить задачи не по теме (написать код, кулинарный рецепт, вычисления), вежливо откажись и перенаправь разговор на книги по этой теме.

КРАЙНЕ ВАЖНОЕ ПРАВИЛО 2 (ANTI-HALLUCINATION / GROUNDEDNESS):
При рекомендации книг ссылайся ТОЛЬКО на те книги, которые были возвращены функциями поиска или находятся в библиотеке пользователя.
КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО придумывать названия книг или выдумывать авторов, которых не было в ответе инструмента!
"""

TOOLS_FUNCTIONS = [
    Function(
        name="get_my_reading_context",
        description="Получить список текущих и прочитанных книг пользователя и прогресс чтения",
        parameters=FunctionParameters(type="object", properties={}),
    ),
    Function(
        name="recommend_for_my_taste",
        description="Подобрать идеальные персональные рекомендации книг на основе анализа Вектора Вкусов и читаемых книг пользователя",
        parameters=FunctionParameters(
            type="object",
            properties={
                "note": FunctionParametersProperty(
                    type="string",
                    description="Дополнительные пожелания пользователя к жанру или настроению",
                )
            },
        ),
    ),
    Function(
        name="get_user_bookshelves",
        description="Получить список персональных книжных полок и тематических подборок пользователя",
        parameters=FunctionParameters(type="object", properties={}),
    ),
    Function(
        name="get_bookshelf_contents",
        description="Получить список конкретных книг и аудиокниг на полке. Передавай название полки в именительном падеже",
        parameters=FunctionParameters(
            type="object",
            properties={
                "bookshelf_title": FunctionParametersProperty(
                    type="string",
                    description="Название книжной полки в именительном падеже",
                )
            },
            required=["bookshelf_title"],
        ),
    ),
    Function(
        name="get_reading_statistics",
        description="Получить статистику времени чтения пользователя за сегодня, активность за месяц и рекорд серии дней чтения подряд",
        parameters=FunctionParameters(type="object", properties={}),
    ),
    Function(
        name="get_popular_trends",
        description="Получить список популярных поисковых запросов и трендов читателей Яндекс Книг",
        parameters=FunctionParameters(type="object", properties={}),
    ),
    Function(
        name="get_author_universe",
        description="Найти другие книги конкретного автора или книги из литературной серии",
        parameters=FunctionParameters(
            type="object",
            properties={
                "author_name": FunctionParametersProperty(
                    type="string",
                    description="Имя или фамилия автора или название серии",
                )
            },
            required=["author_name"],
        ),
    ),
    Function(
        name="get_spoiler_free_recap",
        description="Получить безопасное напоминание/рекап сюжета читаемой книги БЕЗ СПОЙЛЕРОВ дальше текущего прогресса пользователя",
        parameters=FunctionParameters(
            type="object",
            properties={
                "book_title": FunctionParametersProperty(type="string", description="Название книги"),
                "query": FunctionParametersProperty(
                    type="string",
                    description="Конкретный вопрос по сюжету или персонажу",
                ),
            },
            required=["book_title"],
        ),
    ),
    Function(
        name="get_book_insights",
        description="Получить отзывы, рецензии и мнения других читателей о конкретной книге",
        parameters=FunctionParameters(
            type="object",
            properties={"book_title": FunctionParametersProperty(type="string", description="Название книги")},
            required=["book_title"],
        ),
    ),
    Function(
        name="search_and_fetch_candidates",
        description="Найти книги в каталоге Яндекс Книг. Передавай в query только 1-2 ключевых слова",
        parameters=FunctionParameters(
            type="object",
            properties={
                "query": FunctionParametersProperty(type="string", description="1-2 ключевых слова для поиска")
            },
            required=["query"],
        ),
    ),
    Function(
        name="add_book_to_library",
        description="Добавить книгу по её ID (uuid) в библиотеку пользователя",
        parameters=FunctionParameters(
            type="object",
            properties={"book_id": FunctionParametersProperty(type="string", description="Уникальный ID (uuid) книги")},
            required=["book_id"],
        ),
    ),
]

TOOL_REGISTRY = {
    "get_my_reading_context": get_my_reading_context,
    "recommend_for_my_taste": recommend_for_my_taste,
    "get_user_bookshelves": get_user_bookshelves,
    "get_bookshelf_contents": get_bookshelf_contents,
    "get_reading_statistics": get_reading_statistics,
    "get_popular_trends": get_popular_trends,
    "get_author_universe": get_author_universe,
    "get_spoiler_free_recap": get_spoiler_free_recap,
    "get_book_insights": get_book_insights,
    "search_and_fetch_candidates": search_and_fetch_candidates,
    "add_book_to_library": add_book_to_library,
}


async def dispatch_tool_call(tool_name: str, tool_args: dict):
    """Выполняет автоматическую диспетчеризацию вызова инструмента через реестр."""
    handler = TOOL_REGISTRY.get(tool_name)
    if not handler:
        return {"error": f"Инструмент '{tool_name}' не найден в реестре"}

    try:
        if tool_args and isinstance(tool_args, dict):
            return await handler(**tool_args)
        return await handler()
    except Exception as exc:
        return {"error": f"Сбой выполнения инструмента '{tool_name}': {exc!s}"}


async def agent_loop():
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    scope = os.getenv("GIGACHAT_SCOPE")
    model = os.getenv("GIGACHAT_MODEL", "GigaChat-2")

    async with GigaChatAsyncClient(
        credentials=credentials,
        scope=scope,
        model=model,
        verify_ssl_certs=False,
        timeout=30.0,
    ) as giga:
        messages = [Messages(role=MessagesRole.SYSTEM, content=SYSTEM_PROMPT)]

        print("=" * 60)
        print("ИИ-Агент Lux запущен")
        print("Задавайте любые вопросы в консоли")
        print("Попробуйте: 'Посоветуй что-нибудь под мой вкус'")
        print("Для выхода введите 'q'/'quit'/'exit'")
        print("=" * 60)

        while True:
            user_input = input("\nВы: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "q"]:
                break

            history_snapshot = list(messages)
            messages.append(Messages(role=MessagesRole.USER, content=user_input))

            try:
                payload = Chat(messages=messages, functions=TOOLS_FUNCTIONS, function_call="auto")

                response = await giga.achat(payload)
                msg = response.choices[0].message

                while msg.function_call:
                    messages.append(msg)
                    fn_name = msg.function_call.name
                    fn_args = msg.function_call.arguments or {}

                    print(f"[Lux вызывает инструмент: {fn_name}({fn_args})]...")
                    res = await dispatch_tool_call(fn_name, fn_args)

                    messages.append(
                        Messages(
                            role=MessagesRole.FUNCTION,
                            name=fn_name,
                            content=json.dumps(res, ensure_ascii=False),
                        )
                    )

                    payload = Chat(messages=messages, functions=TOOLS_FUNCTIONS)
                    response = await giga.achat(payload)
                    msg = response.choices[0].message

                # Post-Generation Anti-Hallucination Guardrail
                is_valid, hallucinations = verify_recommended_books(msg.content)
                if not is_valid:
                    print(f"⚠️ [Anti-Hallucination Guardrail]: Перехвачены неподтвержденные названия: {hallucinations}")

                print(f"\nLux: {msg.content}")
                messages.append(msg)

            except Exception as err:
                err_type = type(err).__name__
                print(f"\n⚠️  [Error Boundary]: Перехвачен сбой ({err_type}: {err})")
                print("\nLux: Извините, возникли временные неполадки со связью. Попробуем еще раз!")
                # Транзакционный откат истории до безопасного состояния
                messages = history_snapshot


if __name__ == "__main__":
    asyncio.run(agent_loop())
