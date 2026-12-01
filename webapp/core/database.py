
import sqlite3

from contextlib import contextmanager

from webapp.core.config import DATABASE_PATH


@contextmanager
def get_connection():

    connection = sqlite3.connect(
        str(DATABASE_PATH),
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


def initialize_database():

    with get_connection() as connection:

        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                full_name TEXT NOT NULL,

                email TEXT NOT NULL UNIQUE,

                password_hash TEXT NOT NULL,

                created_at INTEGER NOT NULL,

                is_active INTEGER NOT NULL DEFAULT 1

            );

            CREATE TABLE IF NOT EXISTS sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                token_hash TEXT NOT NULL UNIQUE,

                created_at INTEGER NOT NULL,

                expires_at INTEGER NOT NULL,

                FOREIGN KEY(user_id)
                REFERENCES users(id)
                ON DELETE CASCADE

            );

            CREATE INDEX IF NOT EXISTS
            idx_sessions_user_id
            ON sessions(user_id);

            CREATE INDEX IF NOT EXISTS
            idx_sessions_expiry
            ON sessions(expires_at);
            """
        )


if __name__ == "__main__":

    initialize_database()

    print("=" * 65)
    print("RETINAAI DATABASE INITIALIZATION")
    print("=" * 65)

    with get_connection() as connection:

        tables = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

        for table in tables:

            print("Table:", table["name"])

    print("Database:", DATABASE_PATH)

    print("DATABASE INITIALIZATION PASSED!")
