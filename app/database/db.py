import os
from pathlib import Path

from dotenv import load_dotenv
from psycopg_pool import ConnectionPool


# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

# Shared connection pool
_pool = None


def get_connection_pool():

    global _pool

    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from .env")

    if _pool is None:

        _pool = ConnectionPool(
            conninfo=DATABASE_URL,
            min_size=0,
            max_size=5,
            timeout=15,
            max_idle=60,
            max_lifetime=300,
            check=ConnectionPool.check_connection,
            kwargs={
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 3,
            },
            open=True,
        )

    return _pool


def get_db_connection():
    """
    Get a connection from the existing pool.
    """

    return get_connection_pool().connection()


if __name__ == "__main__":

    try:
        with get_db_connection() as conn:

            result = conn.execute(
                "SELECT version(), current_database();"
            ).fetchone()

            print("Database connection successful!")
            print("PostgreSQL version:", result[0])
            print("Database name:", result[1])

    except Exception as error:
        print("Database connection failed!")
        print("Error:", error)