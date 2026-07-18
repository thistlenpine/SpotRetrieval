"""One-time script: runs the Google OAuth consent flow and caches a token."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingest.google_auth import get_credentials  # noqa: E402

if __name__ == "__main__":
    get_credentials()
    print("Google OAuth complete. Token cached in credentials/token.json")
