import os
from uuid import UUID

from app.database.db import get_db_connection


DEFAULT_USER_EMAIL = os.getenv(
    "CHATBOT_USER_EMAIL",
    "owner@personal-ai.local"
)


DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 50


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
    """Return the complete transcript (kept for backward compatibility)."""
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
        {"role": row[0], "content": row[1]}
        for row in rows
    ]


def get_messages_page(
    conversation_id,
    limit=DEFAULT_PAGE_SIZE,
    before=None,
    after=None
):
    """Fetch one message page using a stable (created_at, message_id) cursor.

    - No cursor: fetch the newest page.
    - before=(created_at, message_id): fetch the page before that message.
    - after=(created_at, message_id): fetch the page after that message.

    Returned messages are always in chronological order.
    """
    if before is not None and after is not None:
        raise ValueError("Use either 'before' or 'after', not both.")

    conversation_id = UUID(str(conversation_id))
    limit = max(1, min(int(limit), MAX_PAGE_SIZE))

    base_select = """
        SELECT message_id, role, content, created_at
        FROM messages
        WHERE conversation_id = %s
    """

    with get_db_connection() as conn:
        if before is not None:
            before_created_at, before_message_id = before
            rows = conn.execute(
                base_select + """
                  AND (created_at, message_id) < (%s, %s)
                ORDER BY created_at DESC, message_id DESC
                LIMIT %s;
                """,
                (
                    conversation_id,
                    before_created_at,
                    UUID(str(before_message_id)),
                    limit + 1
                )
            ).fetchall()

            has_more_older = len(rows) > limit
            rows = rows[:limit]
            rows.reverse()
            has_older = has_more_older
            has_newer = bool(rows)

        elif after is not None:
            after_created_at, after_message_id = after
            rows = conn.execute(
                base_select + """
                  AND (created_at, message_id) > (%s, %s)
                ORDER BY created_at ASC, message_id ASC
                LIMIT %s;
                """,
                (
                    conversation_id,
                    after_created_at,
                    UUID(str(after_message_id)),
                    limit + 1
                )
            ).fetchall()

            has_more_newer = len(rows) > limit
            rows = rows[:limit]
            has_older = bool(rows)
            has_newer = has_more_newer

        else:
            rows = conn.execute(
                base_select + """
                ORDER BY created_at DESC, message_id DESC
                LIMIT %s;
                """,
                (conversation_id, limit + 1)
            ).fetchall()

            has_more_older = len(rows) > limit
            rows = rows[:limit]
            rows.reverse()
            has_older = has_more_older
            has_newer = False

    messages = [
        {
            "message_id": str(row[0]),
            "role": row[1],
            "content": row[2],
            "created_at": row[3]
        }
        for row in rows
    ]

    return messages, has_older, has_newer


def save_message(conversation_id, role, content):
    """Save a message and return its database ID and timestamp."""
    conversation_id = UUID(str(conversation_id))

    with get_db_connection() as conn:
        result = conn.execute(
            """
            INSERT INTO messages (
                conversation_id,
                role,
                content
            )
            VALUES (%s, %s, %s)
            RETURNING message_id, created_at;
            """,
            (conversation_id, role, content)
        ).fetchone()

        conn.execute(
            """
            UPDATE conversations
            SET updated_at = NOW()
            WHERE conversation_id = %s;
            """,
            (conversation_id,)
        )

    return {
        "message_id": str(result[0]),
        "created_at": result[1]
    }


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
    """Delete a conversation owned by this user; messages cascade in SQL."""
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
