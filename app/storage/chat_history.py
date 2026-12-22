
import json
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_DIRECTORY = PROJECT_ROOT / "data" / "processed"
DATABASE_PATH = DATABASE_DIRECTORY / "chat_history.db"


def get_connection():

    DATABASE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (

                id TEXT PRIMARY KEY,

                question TEXT NOT NULL,

                answer TEXT NOT NULL,

                retrieved_docs TEXT,

                verification_result TEXT,

                created_at TEXT DEFAULT CURRENT_TIMESTAMP

            )
        """)

        connection.commit()


def save_chat(chat):

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO chat_history (
                id,
                question,
                answer,
                retrieved_docs,
                verification_result
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                chat["id"],
                chat["question"],
                chat["answer"],
                json.dumps(
                    chat["retrieved_docs"],
                    default=str
                ),
                json.dumps(
                    chat["verification_result"],
                    default=str
                )
            )
        )

        connection.commit()


def get_all_chats():

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT id, question, created_at
            FROM chat_history
            ORDER BY created_at DESC, rowid DESC
            """
        ).fetchall()

    return [
        dict(row)
        for row in rows
    ]


def get_chat(chat_id):

    with get_connection() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM chat_history
            WHERE id = ?
            """,
            (chat_id,)
        ).fetchone()

    if row is None:
        return None

    chat = dict(row)

    chat["retrieved_docs"] = json.loads(
        chat["retrieved_docs"] or "[]"
    )

    chat["verification_result"] = json.loads(
        chat["verification_result"] or "{}"
    )

    return chat


def delete_chat(chat_id):

    with get_connection() as connection:

        connection.execute(
            """
            DELETE FROM chat_history
            WHERE id = ?
            """,
            (chat_id,)
        )

        connection.commit()
