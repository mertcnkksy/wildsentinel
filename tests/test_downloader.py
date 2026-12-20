"""Unit tests for WildSentinel image downloading."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from wildsentinel.data.downloader import verify_image


class TestImageVerification(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "test.jpg"

    def test_valid_jpeg(self):
        image = Image.new("RGB", (100, 100), "red")
        image.save(self.path, format="JPEG")

        self.assertTrue(verify_image(self.path))

    def test_missing_file(self):
        self.assertFalse(verify_image(self.path))

    def test_empty_file(self):
        self.path.write_bytes(b"")

        self.assertFalse(verify_image(self.path))

    def test_corrupted_file(self):
        self.path.write_bytes(b"invalid image data")

        self.assertFalse(verify_image(self.path))

    def test_html_response(self):
        self.path.write_text("<html>404 Not Found</html>")

        self.assertFalse(verify_image(self.path))

    def test_png_disguised_as_jpeg(self):
        image = Image.new("RGB", (100, 100), "blue")
        image.save(self.path, format="PNG")

        self.assertFalse(verify_image(self.path))

    def test_truncated_jpeg(self):
        image = Image.new("RGB", (100, 100), "green")
        image.save(self.path, format="JPEG")

        content = self.path.read_bytes()
        self.path.write_bytes(content[:100])

        self.assertFalse(verify_image(self.path))


class TestAtomicDownload(unittest.TestCase):

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

        self.source = self.folder / "source.jpg"
        self.output = self.folder / "output.jpg"

        image = Image.new("RGB", (100, 100), "green")
        image.save(self.source, format="JPEG")

    def test_successful_download(self):
        from wildsentinel.data.downloader import download_once

        result = download_once(self.source.as_uri(), self.output)

        self.assertEqual(result, self.output)
        self.assertTrue(verify_image(self.output))

    def test_identical_content(self):
        from wildsentinel.data.downloader import download_once

        download_once(self.source.as_uri(), self.output)

        self.assertEqual(
            self.source.read_bytes(),
            self.output.read_bytes(),
        )

    def test_invalid_download(self):
        from wildsentinel.data.downloader import download_once

        self.source.write_bytes(b"invalid data")

        with self.assertRaises(ValueError):
            download_once(self.source.as_uri(), self.output)

        self.assertFalse(self.output.exists())

    def test_preserve_existing_file(self):
        from wildsentinel.data.downloader import download_once

        self.output.write_bytes(self.source.read_bytes())
        original = self.output.read_bytes()

        self.source.write_bytes(b"corrupted data")

        with self.assertRaises(ValueError):
            download_once(self.source.as_uri(), self.output)

        self.assertEqual(self.output.read_bytes(), original)

    def test_cleanup_after_failure(self):
        from wildsentinel.data.downloader import download_once

        self.source.write_bytes(b"corrupted data")

        with self.assertRaises(ValueError):
            download_once(self.source.as_uri(), self.output)

        self.assertEqual(list(self.folder.glob("*.part")), [])

    def test_nested_directory_creation(self):
        from wildsentinel.data.downloader import download_once

        output = self.folder / "S1" / "B04" / "image.jpg"

        download_once(self.source.as_uri(), output)

        self.assertTrue(verify_image(output))


class TestRetryDownload(unittest.TestCase):

    def setUp(self):
        from unittest.mock import patch
        from wildsentinel.data.downloader import download_with_retry

        self.download = download_with_retry
        self.url = "https://example.com/test.jpg"
        self.output = Path("test.jpg")

        self.mock_download = self.enterContext(
            patch("wildsentinel.data.downloader.download_once")
        )

        self.mock_sleep = self.enterContext(
            patch("time.sleep")
        )

    def test_first_attempt_success(self):
        self.mock_download.return_value = self.output

        result = self.download(self.url, self.output)

        self.assertEqual(result, self.output)
        self.mock_download.assert_called_once()
        self.mock_sleep.assert_not_called()

    def test_retry_then_success(self):
        self.mock_download.side_effect = [
            TimeoutError(),
            TimeoutError(),
            self.output,
        ]

        result = self.download(self.url, self.output)

        self.assertEqual(result, self.output)
        self.assertEqual(self.mock_download.call_count, 3)

    def test_exponential_backoff(self):
        self.mock_download.side_effect = TimeoutError()

        with self.assertRaises(TimeoutError):
            self.download(self.url, self.output)

        delays = [
            call.args[0]
            for call in self.mock_sleep.call_args_list
        ]

        self.assertEqual(delays, [2, 4, 8])

    def test_retry_limit(self):
        self.mock_download.side_effect = TimeoutError()

        with self.assertRaises(TimeoutError):
            self.download(self.url, self.output, max_retries=3)

        self.assertEqual(self.mock_download.call_count, 4)

    def test_http_404_no_retry(self):
        from urllib.error import HTTPError

        self.mock_download.side_effect = HTTPError(
            self.url, 404, "Not Found", None, None
        )

        with self.assertRaises(HTTPError):
            self.download(self.url, self.output)

        self.mock_download.assert_called_once()
        self.mock_sleep.assert_not_called()

    def test_http_503_retry(self):
        from urllib.error import HTTPError

        self.mock_download.side_effect = [
            HTTPError(self.url, 503, "Unavailable", None, None),
            self.output,
        ]

        result = self.download(self.url, self.output)

        self.assertEqual(result, self.output)
        self.assertEqual(self.mock_download.call_count, 2)

    def test_negative_retries(self):
        with self.assertRaises(ValueError):
            self.download(self.url, self.output, max_retries=-1)

    def test_invalid_timeout(self):
        with self.assertRaises(ValueError):
            self.download(self.url, self.output, timeout=0)

    def test_negative_delay(self):
        with self.assertRaises(ValueError):
            self.download(self.url, self.output, retry_delay=-1)


class TestResumeDownload(unittest.TestCase):

    def setUp(self):
        from unittest.mock import patch
        from wildsentinel.data.downloader import download_or_skip

        self.download = download_or_skip
        self.url = "https://example.com/image.jpg"
        self.output = Path("test.jpg")

        self.mock_verify = self.enterContext(
            patch("wildsentinel.data.downloader.verify_image")
        )

        self.mock_download = self.enterContext(
            patch("wildsentinel.data.downloader.download_with_retry")
        )

    def test_skip_valid_image(self):
        self.mock_verify.return_value = True

        result = self.download(self.url, self.output)

        self.assertEqual(result, "skipped")
        self.mock_download.assert_not_called()

    def test_download_missing_image(self):
        self.mock_verify.return_value = False

        result = self.download(self.url, self.output)

        self.assertEqual(result, "downloaded")
        self.mock_download.assert_called_once()

    def test_force_download(self):
        self.mock_verify.return_value = True

        result = self.download(
            self.url,
            self.output,
            skip_existing=False,
        )

        self.assertEqual(result, "downloaded")
        self.mock_download.assert_called_once()

    def test_forward_download_parameters(self):
        self.mock_verify.return_value = False

        self.download(
            self.url,
            self.output,
            timeout=15,
            max_retries=5,
            retry_delay=3,
        )

        self.mock_download.assert_called_once_with(
            url=self.url,
            destination=self.output,
            timeout=15,
            max_retries=5,
            retry_delay=3,
        )

    def test_download_failure_propagates(self):
        self.mock_verify.return_value = False
        self.mock_download.side_effect = TimeoutError()

        with self.assertRaises(TimeoutError):
            self.download(self.url, self.output)


class TestDiskSpace(unittest.TestCase):

    def setUp(self):
        from unittest.mock import patch
        from wildsentinel.data.downloader import check_disk_space

        self.check = check_disk_space

        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

        self.mock_disk = self.enterContext(
            patch("shutil.disk_usage")
        )

    def test_sufficient_space(self):
        self.mock_disk.return_value.free = 50 * 1024**3

        result = self.check(self.folder, 10)

        self.assertEqual(result, 50.0)

    def test_insufficient_space(self):
        self.mock_disk.return_value.free = 5 * 1024**3

        with self.assertRaises(RuntimeError):
            self.check(self.folder, 10)

    def test_exact_threshold(self):
        self.mock_disk.return_value.free = 10 * 1024**3

        result = self.check(self.folder, 10)

        self.assertEqual(result, 10.0)

    def test_negative_threshold(self):
        with self.assertRaises(ValueError):
            self.check(self.folder, -1)

    def test_non_finite_threshold(self):
        for value in [float("inf"), float("-inf"), float("nan")]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.check(self.folder, value)
