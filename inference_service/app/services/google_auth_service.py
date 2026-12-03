from pathlib import Path

from google.oauth2 import service_account


class GoogleAuthService:
    def __init__(self, credentials_path: Path):
        self.credentials_path = credentials_path

    def load_credentials(self):
        if not self.credentials_path.exists():
            raise FileNotFoundError(
                f"Google credentials file not found: {self.credentials_path}"
            )

        return service_account.Credentials.from_service_account_file(
            str(self.credentials_path)
        )
