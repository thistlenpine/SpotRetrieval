"""OAuth desktop flow for Google Drive/Docs/Sheets read-only access."""
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from config import GOOGLE_CLIENT_SECRET_PATH, GOOGLE_SCOPES, GOOGLE_TOKEN_PATH


def get_credentials() -> Credentials:
    """Load cached credentials, refreshing or running the consent flow as needed."""
    creds = None
    if GOOGLE_TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(GOOGLE_TOKEN_PATH), GOOGLE_SCOPES)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())

    if not creds or not creds.valid:
        if not GOOGLE_CLIENT_SECRET_PATH.exists():
            raise FileNotFoundError(
                f"Missing Google OAuth client secret at {GOOGLE_CLIENT_SECRET_PATH}. "
                "See README.md for setup steps."
            )
        flow = InstalledAppFlow.from_client_secrets_file(
            str(GOOGLE_CLIENT_SECRET_PATH), GOOGLE_SCOPES
        )
        creds = flow.run_local_server(port=0)

    GOOGLE_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOOGLE_TOKEN_PATH.write_text(creds.to_json())
    return creds
