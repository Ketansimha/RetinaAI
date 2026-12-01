
import json
import time
import uuid

from webapp.core.database import get_connection


MAX_SAVED_ANALYSES = 10
MAX_STORAGE_BYTES = 50 * 1024 * 1024


def initialize_history():

    with get_connection() as connection:

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                experiment TEXT NOT NULL,
                model TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                top_probability REAL NOT NULL,
                probabilities TEXT NOT NULL,
                image BLOB NOT NULL,
                media_type TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS
                idx_analyses_user
                ON analyses(user_id, created_at);
        """)


def save_analysis(user_id, result, image_bytes):

    analysis_id = uuid.uuid4().hex

    media_type = (
        "image/png"
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        else "image/jpeg"
    )

    with get_connection() as connection:

        connection.execute("BEGIN IMMEDIATE")

        usage = connection.execute("""
            SELECT COUNT(*) AS records,
                   COALESCE(SUM(LENGTH(image)), 0) AS size
            FROM analyses
            WHERE user_id = ?
        """, (user_id,)).fetchone()

        if (
            usage["records"] >= MAX_SAVED_ANALYSES
            or usage["size"] + len(image_bytes)
            > MAX_STORAGE_BYTES
        ):

            raise ValueError(
                "History storage limit reached. "
                "Delete an older analysis first."
            )

        connection.execute("""
            INSERT INTO analyses (
                id, user_id, experiment, model,
                predicted_class, top_probability,
                probabilities, image, media_type,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis_id,
            user_id,
            result["experiment"],
            result["model"],
            result["predicted_class"],
            float(result["top_probability"]),
            json.dumps(
                result["probabilities"],
                allow_nan=False
            ),
            image_bytes,
            media_type,
            int(time.time())
        ))

    return analysis_id


def list_analyses(user_id):

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT id, experiment, model,
                   predicted_class, top_probability,
                   created_at, probabilities
            FROM analyses
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
        """, (user_id,)).fetchall()

    records = []

    for row in rows:

        record = dict(row)

        record["probabilities"] = json.loads(
            record["probabilities"]
        )

        records.append(record)

    return records


def get_analysis_image(user_id, analysis_id):

    with get_connection() as connection:

        row = connection.execute("""
            SELECT image, media_type
            FROM analyses
            WHERE id = ? AND user_id = ?
        """, (analysis_id, user_id)).fetchone()

    return row


def delete_analysis(user_id, analysis_id):

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM analyses
            WHERE id = ? AND user_id = ?
        """, (analysis_id, user_id))

        return cursor.rowcount == 1
