import hashlib
import io
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from scripts.download_datasets import fetch


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "baby" / "dataset.pkl"
        self.raw = pickle.dumps({"train": [[1, 2]], "val": [[3]], "test": [[4]]})
        self.spec = {
            "source_url": "https://example.org/dataset.pkl",
            "sha256": hashlib.sha256(self.raw).hexdigest(),
            "summary": {"users": 1, "unique_items": 4, "max_item_id": 4,
                        "interactions": {"train": 2, "val": 1, "test": 1}},
        }

    @patch("scripts.download_datasets.urlopen")
    def test_verified_file_is_reused_offline(self, download):
        download.return_value = io.BytesIO(self.raw)
        fetch(self.path, self.spec)
        fetch(self.path, self.spec)
        self.assertEqual(download.call_count, 1)
        self.assertEqual(self.path.read_bytes(), self.raw)

    @patch("scripts.download_datasets.urlopen")
    def test_mismatched_local_file_is_preserved(self, download):
        self.path.parent.mkdir()
        self.path.write_bytes(b"local copy")
        with self.assertRaisesRegex(ValueError, "checksum"):
            fetch(self.path, self.spec)
        download.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"local copy")

    @patch("scripts.download_datasets.urlopen")
    def test_failed_downloads_leave_no_dataset(self, download):
        download.return_value = io.BytesIO(b"bad data")
        with self.assertRaisesRegex(ValueError, "checksum"):
            fetch(self.path, self.spec)
        download.return_value = io.BytesIO(self.raw)
        with self.assertRaisesRegex(ValueError, "counts"):
            fetch(self.path, dict(self.spec, summary={}))
        download.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            fetch(self.path, self.spec)
        self.assertEqual(list(self.path.parent.iterdir()), [])
