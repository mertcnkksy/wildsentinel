"""Unit tests for SQLite perceptual hash storage."""

import os
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from wildsentinel.data.hash_database import (
    HASH_VERSION,
    open_database,
    count_hashes,
    upsert_hashes,
    get_pending_records,
)


class TestHashDatabase(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.path = self.root / "cache.sqlite3"

        self.conn = open_database(self.path)
        self.addCleanup(self.conn.close)

        self.record = {
            "sequence_id": "seq1",
            "file_name": "image.jpg",
            "location": "I09",
            "label": "empty",
            "split": "train",
            "dhash": "0123456789abcdef",
            "error": None,
        }

        self.image = self.root / "image.jpg"
        self.image.write_bytes(b"sample image data")

    def insert(self):
        return upsert_hashes(
            self.conn, [self.record], self.root
        )

    def pending(self):
        return get_pending_records(
            self.conn, [self.record], self.root
        )

    def test_database_creation(self):
        self.assertTrue(self.path.exists())
        self.assertEqual(count_hashes(self.conn), 0)

    def test_insert(self):
        self.assertEqual(self.insert(), 1)
        self.assertEqual(count_hashes(self.conn), 1)

    def test_duplicate_insert(self):
        self.insert()
        self.assertEqual(self.insert(), 0)
        self.assertEqual(count_hashes(self.conn), 1)

    def test_update(self):
        self.insert()
        self.record["label"] = "elephant"

        self.assertEqual(self.insert(), 1)

        row = self.conn.execute(
            "SELECT label FROM image_hashes"
        ).fetchone()

        self.assertEqual(row["label"], "elephant")
        self.assertEqual(count_hashes(self.conn), 1)

    def test_empty_batch(self):
        self.assertEqual(
            upsert_hashes(self.conn, [], self.root), 0
        )

    def test_skip_failed_record(self):
        self.record["error"] = "Download failed"

        self.assertEqual(self.insert(), 0)
        self.assertEqual(count_hashes(self.conn), 0)

    def test_skip_missing_hash(self):
        self.record["dhash"] = None
        self.assertEqual(self.insert(), 0)

    def test_invalid_hash(self):
        self.record["dhash"] = "invalid"

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert()

    def test_invalid_split(self):
        self.record["split"] = "unknown"

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert()

    def test_transaction_rollback(self):
        self.insert()

        valid = {
            **self.record,
            "label": "elephant",
        }

        invalid = {
            **self.record,
            "dhash": "invalid",
        }

        with self.assertRaises(sqlite3.IntegrityError):
            upsert_hashes(
                self.conn,
                [valid, invalid],
                self.root,
            )

        row = self.conn.execute(
            "SELECT label FROM image_hashes"
        ).fetchone()

        self.assertEqual(row["label"], "empty")
        self.assertEqual(count_hashes(self.conn), 1)
        self.assertFalse(self.conn.in_transaction)

    def test_database_persistence(self):
        self.insert()
        self.conn.close()

        self.conn = open_database(self.path)
        self.addCleanup(self.conn.close)

        self.assertEqual(count_hashes(self.conn), 1)
        self.assertEqual(self.pending(), [])

    def test_uncached_record(self):
        self.assertEqual(self.pending(), [self.record])

    def test_cached_record(self):
        self.insert()
        self.assertEqual(self.pending(), [])

    def test_file_size_change(self):
        self.insert()

        stat = self.image.stat()
        self.image.write_bytes(b"modified")

        os.utime(
            self.image,
            ns=(stat.st_atime_ns, stat.st_mtime_ns),
        )

        self.assertEqual(self.pending(), [self.record])

    def test_file_timestamp_change(self):
        self.insert()

        stat = self.image.stat()

        os.utime(
            self.image,
            ns=(
                stat.st_atime_ns,
                stat.st_mtime_ns + 10_000_000_000,
            ),
        )

        self.assertEqual(self.pending(), [self.record])

    def test_missing_file(self):
        self.insert()
        self.image.unlink()

        self.assertEqual(self.pending(), [self.record])

    def test_hash_version_change(self):
        self.insert()

        self.conn.execute(
            "UPDATE image_hashes SET hash_version = ?",
            ("old-version",),
        )
        self.conn.commit()

        self.assertEqual(self.pending(), [self.record])

    def test_metadata_change(self):
        self.insert()

        for key, value in (
            ("label", "zebra"),
            ("location", "B04"),
            ("sequence_id", "seq2"),
            ("split", "val"),
        ):
            with self.subTest(key=key):
                modified = {**self.record, key: value}

                pending = get_pending_records(
                    self.conn, [modified], self.root
                )

                self.assertEqual(pending, [modified])

    def test_hash_version_storage(self):
        self.insert()

        row = self.conn.execute(
            "SELECT hash_version FROM image_hashes"
        ).fetchone()

        self.assertEqual(row["hash_version"], HASH_VERSION)

    def test_database_integrity(self):
        self.insert()

        result = self.conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        self.assertEqual(result, "ok")


if __name__ == "__main__":
    unittest.main()
