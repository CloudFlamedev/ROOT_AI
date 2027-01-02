from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver

from app.database.db import DATABASE_URL
from app.graph import build_graph


def create_chatbot_resources():

    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    # Create PostgreSQL connection pool resilient to Neon idle SSL drops
    pool = ConnectionPool(
        conninfo=DATABASE_URL,
        min_size=0,
        max_size=5,
        timeout=15,
        max_idle=60,
        max_lifetime=300,
        check=ConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 3,
        },
    )

    # Create LangGraph checkpointer
    checkpointer = PostgresSaver(pool)

    # Create checkpoint tables if required
    checkpointer.setup()

    # Build graph with persistent memory
    chatbot = build_graph(checkpointer=checkpointer)

    return pool, checkpointer, chatbot