import os
from uuid import UUID

from app.database.db import get_db_connection


DEFAULT_USER_EMAIL = os.getenv(
    "CHATBOT_USER_EMAIL",
    "owner@personal-ai.local"
)


def get_or_create_user():

    with get_db_connection() as conn:

        result = conn.execute(
            """
            INSERT INTO users (email)
            VALUES (%s)
            ON CONFLICT (email)
            DO UPDATE SET email = EXCLUDED.email
            RETURNING user_id;
            """,
            (DEFAULT_USER_EMAIL,)
        ).fetchone()

    return result[0]


def create_conversation(user_id):

    with get_db_connection() as conn:

        result = conn.execute(
            """
            INSERT INTO conversations (user_id)
            VALUES (%s)
            RETURNING conversation_id;
            """,
            (user_id,)
        ).fetchone()

    return str(result[0])


def list_conversations(user_id):

    with get_db_connection() as conn:

        rows = conn.execute(
            """
            SELECT conversation_id, title, updated_at
            FROM conversations
            WHERE user_id = %s
            ORDER BY updated_at DESC;
            """,
            (user_id,)
        ).fetchall()

    return [
        {
            "conversation_id": str(row[0]),
            "title": row[1],
            "updated_at": row[2]
        }
        for row in rows
    ]


def get_messages(conversation_id):

    conversation_id = UUID(str(conversation_id))

    with get_db_connection() as conn:

        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = %s
            ORDER BY created_at ASC, message_id ASC;
            """,
            (conversation_id,)
        ).fetchall()

    return [
        {
            "role": row[0],
            "content": row[1]
        }
        for row in rows
    ]


def save_message(conversation_id, role, content):

    conversation_id = UUID(str(conversation_id))

    with get_db_connection() as conn:

        conn.execute(
            """
            INSERT INTO messages (
                conversation_id,
                role,
                content
            )
            VALUES (%s, %s, %s);
            """,
            (conversation_id, role, content)
        )

        conn.execute(
            """
            UPDATE conversations
            SET updated_at = NOW()
            WHERE conversation_id = %s;
            """,
            (conversation_id,)
        )


def update_conversation_title(conversation_id, title):

    conversation_id = UUID(str(conversation_id))

    title = title.strip()[:60]

    if not title:
        return

    with get_db_connection() as conn:

        conn.execute(
            """
            UPDATE conversations
            SET title = %s, updated_at = NOW()
            WHERE conversation_id = %s;
            """,
            (title, conversation_id)
        )


def delete_conversation(conversation_id, user_id):
    """
    Delete a conversation owned by the given user.

    Messages are deleted automatically through
    ON DELETE CASCADE in the database schema.
    """

    conversation_id = UUID(str(conversation_id))
    user_id = UUID(str(user_id))

    with get_db_connection() as conn:

        result = conn.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = %s
              AND user_id = %s
            RETURNING conversation_id;
            """,
            (conversation_id, user_id)
        ).fetchone()

    return result is not None