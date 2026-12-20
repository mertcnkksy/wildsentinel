"""Download progress tracking utilities."""

from dataclasses import dataclass, field
from time import perf_counter


@dataclass
class DownloadProgress:
    """Track download statistics and elapsed time."""

    total: int
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    downloaded_bytes: int = 0
    start_time: float = field(default_factory=perf_counter)

    @property
    def processed(self) -> int:
        return self.downloaded + self.skipped + self.failed

    @property
    def elapsed(self) -> float:
        return perf_counter() - self.start_time

    @property
    def percentage(self) -> float:
        if self.total == 0:
            return 0.0

        return self.processed / self.total * 100

    @property
    def speed_mib(self) -> float:
        elapsed = self.elapsed

        if elapsed <= 0:
            return 0.0

        return self.downloaded_bytes / (1024 ** 2) / elapsed

    @property
    def remaining_seconds(self) -> float | None:
        if self.processed == 0:
            return None

        remaining = self.total - self.processed

        return remaining * self.elapsed / self.processed

    def update(self, result: dict) -> None:
        """Update counters using a worker result."""

        status = result["status"]

        if status == "downloaded":
            self.downloaded += 1
            self.downloaded_bytes += result["size_bytes"]

        elif status == "skipped":
            self.skipped += 1

        elif status == "failed":
            self.failed += 1

        else:
            raise ValueError(f"Unknown status: {status}")


def format_duration(seconds: float | None) -> str:
    """Format seconds as HH:MM:SS."""

    if seconds is None:
        return "--:--:--"

    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def format_progress(progress: DownloadProgress) -> str:
    """Create a human-readable download progress line."""

    return (
        f"[{progress.percentage:6.2f}%] "
        f"{progress.processed:,}/{progress.total:,} | "
        f"Downloaded: {progress.downloaded:,} | "
        f"Skipped: {progress.skipped:,} | "
        f"Failed: {progress.failed:,} | "
        f"Speed: {progress.speed_mib:.2f} MiB/s | "
        f"Elapsed: {format_duration(progress.elapsed)} | "
        f"ETA: {format_duration(progress.remaining_seconds)}"
    )
