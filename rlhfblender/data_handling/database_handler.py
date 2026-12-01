import asyncio
import sqlite3
from typing import Any, TypeVar

from databases import Database
from pydantic import BaseModel

"""
    database_handler.py - Wrapper with static methods which wrap database access operations. For each method, the db
    connection has to be supplied

    Commonly used from Trainer & DataHandler/Server instances to make sure schemas are in sync
"""

T = TypeVar("T", bound=BaseModel)

_LOOP_LOCKS: dict[int, asyncio.Lock] = {}
_WAL_INITIALIZED_DBS: set[int] = set()


def _get_db_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    key = id(loop)
    lock = _LOOP_LOCKS.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _LOOP_LOCKS[key] = lock
    return lock


async def _ensure_connected(cursor: Database) -> None:
    if not cursor.is_connected:
        await cursor.connect()
    db_id = id(cursor)
    if db_id not in _WAL_INITIALIZED_DBS:
        _WAL_INITIALIZED_DBS.add(db_id)
        if str(cursor.url).startswith("sqlite"):
            try:
                await cursor.execute("PRAGMA journal_mode=WAL")
                await cursor.execute("PRAGMA busy_timeout=15000")
            except Exception:
                pass


async def _execute_write(cursor: Database, query: str) -> Any:
    lock = _get_db_lock()
    async with lock:
        await _ensure_connected(cursor)
        for attempt in range(5):
            try:
                return await cursor.execute(query)
            except sqlite3.OperationalError as exc:
                if attempt == 4 or ("locked" not in str(exc).lower() and "readonly" not in str(exc).lower()):
                    raise
                await asyncio.sleep(0.05 * (attempt + 1))


async def _fetch_all(cursor: Database, query: str) -> list[Any]:
    await _ensure_connected(cursor)
    for attempt in range(4):
        try:
            return await cursor.fetch_all(query)
        except sqlite3.OperationalError:
            if attempt == 3:
                raise
            await asyncio.sleep(0.04 * (attempt + 1))
    return []


async def _fetch_one(cursor: Database, query: str) -> Any:
    await _ensure_connected(cursor)
    for attempt in range(4):
        try:
            return await cursor.fetch_one(query)
        except sqlite3.OperationalError:
            if attempt == 3:
                raise
            await asyncio.sleep(0.04 * (attempt + 1))
    return None


def dict_factory(crs, row) -> dict:
    d = {}
    for idx, col in enumerate(crs.description):
        d[col[0]] = row[idx]
    return d


async def create_table_from_model(cursor: Database, model: type[T], table_name: str | None = None) -> None:
    """
    Creates a new project table in the database dynamically based on the Project DataModel
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: None
    """
    table_name = model.__name__ if table_name is None else table_name
    query = "CREATE TABLE IF NOT EXISTS " + table_name + " ("
    for field in model.__annotations__:
        if field == "id":
            query += "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        else:
            # If int type is not specified, default to TEXT
            if model.__annotations__[field] is int:
                query += field + " INTEGER,"
            else:
                query += field + " TEXT,"
    query = query[:-1] + ")"
    return await _execute_write(cursor, query)


async def get_columns_names(cursor: Database, model: type[T], table_name: str | None = None) -> list[str]:
    """
    Returns all column nmaes from a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: List[str]
    """
    table_name = model.__name__ if table_name is None else table_name
    query = "PRAGMA table_info(" + table_name + ")"
    rows = await _fetch_all(cursor, query)
    return [row[1] for row in rows]


async def get_all(cursor: Database, model: type[T], table_name: str | None = None) -> list[T]:
    """
    Returns all rows from a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: List[model]
    """
    table_name = model.__name__ if table_name is None else table_name
    query = "SELECT * FROM " + table_name
    rows = await _fetch_all(cursor, query)
    return [model(**{**row}) for row in rows]


async def get_single_entry(
    cursor: Database, model: type[T], key: int | str, key_column: str | None = "id", table_name: str | None = None
) -> T:
    """
    Returns a single entry from a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param id: int
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: model
    """
    table_name = model.__name__ if table_name is None else table_name
    column = "id" if key_column is None else key_column
    formatted_key = str(key) if isinstance(key, int) else '"' + str(key) + '"'
    query = "SELECT * FROM " + table_name + " WHERE " + column + " = " + formatted_key
    row = await _fetch_one(cursor, query)
    return model(**{**row})


async def check_if_exists(
    cursor: Database, model: type[T], key: int | str, key_column: str | None = "id", table_name: str | None = None
) -> bool:
    """
    Checks if an entry exists in a table with a given model. If no key_column is specified, the id is used, otherwise
    the specified column is used.
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param key: any
    :param key_column: Optional[str] - If not specified, the id column is used
    :param table_name:  Optional[str] - If not specified, the model name is used
    """
    table_name = model.__name__ if table_name is None else table_name
    column = "id" if key_column is None else key_column
    formatted_key = str(key) if isinstance(key, int) else '"' + str(key) + '"'
    query = "SELECT * FROM " + table_name + " WHERE " + column + " = " + formatted_key
    row = await _fetch_one(cursor, query)
    return row is not None


async def add_entry(
    cursor: Database,
    model: type[T],
    data: dict,
    table_name: str | None = None,
) -> None:
    """
    Adds a single entry to a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param data: dict
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: None
    """
    table_name = model.__name__ if table_name is None else table_name
    default_model = model(id=-1)
    query = "INSERT INTO " + table_name + " ("
    for field in model.__annotations__:
        if field == "id":
            continue
        query += field + ","
    query = query[:-1] + ") VALUES ("
    # for each field not in data, take default from data model
    for field in model.__annotations__:
        if field == "id":
            continue
        data_field = data[field] if field in data else default_model.__getattribute__(field)

        if model.__annotations__[field] is int:
            query += str(data_field) + ","
        elif model.__annotations__[field] is dict:
            query += '"' + str(data_field) + '",'
        elif model.__annotations__[field] is list:
            query += '"' + str(data_field) + '",'
        else:
            query += '"' + str(data_field) + '",'

    query = query[:-1] + ")"
    await _execute_write(cursor, query)


async def update_entry(
    cursor: Database,
    model: type[T],
    key: int,
    key_column: str = "id",
    data: dict | None = None,
    table_name: str | None = None,
) -> None:
    """
    Updates a single entry from a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param id: int
    :param data: dict
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: None
    """
    table_name = model.__name__ if table_name is None else table_name
    query = "UPDATE " + table_name + " SET "

    if data is None:
        data = {}

    for field in data:
        data_field = data[field]

        if model.__annotations__[field] is int:
            query += field + "=" + str(data_field) + ","
        elif model.__annotations__[field] is dict:
            query += field + "=" + '"' + str(data_field) + '",'
        elif model.__annotations__[field] is list:
            query += field + "=" + '"' + str(data_field) + '",'
        else:
            query += field + "=" + '"' + str(data_field) + '",'
    formatted_key = str(key) if isinstance(key, int) else '"' + str(key) + '"'
    query = query[:-1] + " WHERE " + key_column + " = " + formatted_key
    await _execute_write(cursor, query)


async def delete_entry(
    cursor: Database,
    model: type[T],
    key: int,
    key_column: str = "id",
    table_name: str | None = None,
) -> None:
    """
    Deletes a single entry from a table with a given model
    :param cursor: sqlite3.Cursor
    :param model: pydantics.BaseModel
    :param id: int
    :param table_name:  Optional[str] - If not specified, the model name is used
    :return: None
    """
    table_name = model.__name__ if table_name is None else table_name
    formatted_key = str(key) if isinstance(key, int) else '"' + str(key) + '"'
    query = "DELETE FROM " + table_name + " WHERE " + key_column + " = " + formatted_key
    await _execute_write(cursor, query)
