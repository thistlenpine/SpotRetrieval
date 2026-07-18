"""Walks DRIVE_ROOT and yields ingestible files, hard-excluding private dirs."""
import logging
from dataclasses import dataclass
from pathlib import Path

from config import DRIVE_ROOT, EXCLUDED_DIR_NAMES, GOOGLE_STUB_EXTENSIONS, LOCAL_EXTENSIONS

logger = logging.getLogger(__name__)


@dataclass
class DriveFile:
    path: Path
    kind: str  # "local" or "google_stub"


def iter_drive_files(root: Path = DRIVE_ROOT):
    """Yield DriveFile entries for every ingestible file under root.

    Any directory whose name matches EXCLUDED_DIR_NAMES is skipped at any
    depth (not just the top level), and is never descended into.
    """
    for dirpath, dirnames, filenames in _walk(root):
        for name in filenames:
            path = Path(dirpath) / name
            suffix = path.suffix.lower()
            if suffix in GOOGLE_STUB_EXTENSIONS:
                yield DriveFile(path=path, kind="google_stub")
            elif suffix in LOCAL_EXTENSIONS:
                yield DriveFile(path=path, kind="local")


def _walk(root: Path):
    import os

    for dirpath, dirnames, filenames in os.walk(root):
        excluded = [d for d in dirnames if d in EXCLUDED_DIR_NAMES]
        for d in excluded:
            logger.info("Excluding directory: %s", Path(dirpath) / d)
        dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIR_NAMES]
        yield dirpath, dirnames, filenames
