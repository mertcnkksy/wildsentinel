"""SQLite storage for perceptual image hashes."""

import sqlite3
from pathlib import Path


HASH_VERSION = "dhash64-strip100-lanczos-v1"


def open_database(path: str | Path) -> sqlite3.Connection:
    """Open or create the image hash database."""

    database_path = Path(path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        database_path,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA busy_timeout=30000")

        initialize_database(connection)

    except Exception:
        connection.close()
        raise

    return connection


def initialize_database(
    connection: sqlite3.Connection,
) -> None:
    """Create the hash cache schema and indexes."""

    with connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS image_hashes (
                file_name TEXT PRIMARY KEY NOT NULL,
                sequence_id TEXT NOT NULL,
                location TEXT NOT NULL,
                label TEXT NOT NULL,
                split TEXT NOT NULL
                    CHECK (split IN ('train', 'val', 'test')),
                dhash TEXT NOT NULL
                    CHECK (
                        length(dhash) = 16
                        AND dhash NOT GLOB '*[^0-9a-f]*'
                    ),
                file_size INTEGER NOT NULL
                    CHECK (file_size > 0),
                mtime_ns INTEGER NOT NULL,
                hash_version TEXT NOT NULL,
                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_hash_location_label
            ON image_hashes (split, location, label)
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_hash_sequence
            ON image_hashes (sequence_id)
        """)


def count_hashes(connection: sqlite3.Connection) -> int:
    """Return the number of cached image hashes."""

    row = connection.execute(
        "SELECT COUNT(*) FROM image_hashes"
    ).fetchone()

    return int(row[0])


def upsert_hashes(
    connection: sqlite3.Connection,
    records: list[dict],
    image_dir: str | Path,
) -> int:
    """Insert or update successfully computed image hashes."""

    root = Path(image_dir)
    rows = []

    for record in records:
        if record.get("error") is not None:
            continue

        if record.get("dhash") is None:
            continue

        path = root / record["file_name"]
        stat = path.stat()

        rows.append((
            record["file_name"],
            record["sequence_id"],
            record["location"],
            record["label"],
            record["split"],
            record["dhash"],
            stat.st_size,
            stat.st_mtime_ns,
            HASH_VERSION,
        ))

    if not rows:
        return 0

    before = connection.total_changes

    connection.execute("SAVEPOINT hash_batch_write")

    try:
        connection.executemany("""
            INSERT INTO image_hashes (
                file_name,
                sequence_id,
                location,
                label,
                split,
                dhash,
                file_size,
                mtime_ns,
                hash_version
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(file_name) DO UPDATE SET
                sequence_id = excluded.sequence_id,
                location = excluded.location,
                label = excluded.label,
                split = excluded.split,
                dhash = excluded.dhash,
                file_size = excluded.file_size,
                mtime_ns = excluded.mtime_ns,
                hash_version = excluded.hash_version
            WHERE
                image_hashes.sequence_id != excluded.sequence_id
                OR image_hashes.location != excluded.location
                OR image_hashes.label != excluded.label
                OR image_hashes.split != excluded.split
                OR image_hashes.dhash != excluded.dhash
                OR image_hashes.file_size != excluded.file_size
                OR image_hashes.mtime_ns != excluded.mtime_ns
                OR image_hashes.hash_version != excluded.hash_version
        """, rows)

        connection.execute("RELEASE SAVEPOINT hash_batch_write")

    except BaseException:
        connection.execute("ROLLBACK TO SAVEPOINT hash_batch_write")
        connection.execute("RELEASE SAVEPOINT hash_batch_write")
        raise

    return connection.total_changes - before


def get_pending_records(
    connection: sqlite3.Connection,
    records: list[dict],
    image_dir: str | Path,
) -> list[dict]:
    """Return records requiring hash computation or refresh."""

    root = Path(image_dir)
    pending = []

    cached = {
        row["file_name"]: row
        for row in connection.execute("""
            SELECT
                file_name,
                sequence_id,
                location,
                label,
                split,
                file_size,
                mtime_ns,
                hash_version
            FROM image_hashes
        """)
    }

    for record in records:
        name = record["file_name"]
        previous = cached.get(name)

        if previous is None:
            pending.append(record)
            continue

        if previous["hash_version"] != HASH_VERSION:
            pending.append(record)
            continue

        if any(
            previous[key] != record[key]
            for key in (
                "sequence_id",
                "location",
                "label",
                "split",
            )
        ):
            pending.append(record)
            continue

        try:
            stat = (root / name).stat()

        except OSError:
            pending.append(record)
            continue

        if (
            stat.st_size != previous["file_size"]
            or stat.st_mtime_ns != previous["mtime_ns"]
        ):
            pending.append(record)

    return pending
