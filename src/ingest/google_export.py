"""Resolves .gdoc/.gsheet/.gslides stub files to their real content via the
Google Drive/Docs/Sheets APIs."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

from googleapiclient.discovery import build

from ingest.google_auth import get_credentials

_FILE_ID_RE = re.compile(r"[-\w]{25,}")


@dataclass
class ExportedDoc:
    file_id: str
    name: str
    web_view_link: str
    modified_time: str
    text: str


def _extract_file_id(stub_path: Path) -> str:
    data = json.loads(stub_path.read_text(encoding="utf-8"))
    for key in ("doc_id", "resource_id"):
        if key in data:
            match = _FILE_ID_RE.search(data[key])
            if match:
                return match.group(0)
    if "url" in data:
        match = _FILE_ID_RE.search(data["url"])
        if match:
            return match.group(0)
    raise ValueError(f"Could not find a Drive file id in stub file {stub_path}")


class GoogleExporter:
    def __init__(self):
        creds = get_credentials()
        self.drive = build("drive", "v3", credentials=creds)
        self.sheets = build("sheets", "v4", credentials=creds)

    def export(self, stub_path: Path) -> ExportedDoc:
        file_id = _extract_file_id(stub_path)
        meta = (
            self.drive.files()
            .get(fileId=file_id, fields="name,mimeType,modifiedTime,webViewLink")
            .execute()
        )
        mime_type = meta["mimeType"]

        if mime_type == "application/vnd.google-apps.spreadsheet":
            text = self._export_sheet(file_id)
        elif mime_type in (
            "application/vnd.google-apps.document",
            "application/vnd.google-apps.presentation",
        ):
            raw = self.drive.files().export(fileId=file_id, mimeType="text/plain").execute()
            text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        else:
            raise ValueError(f"Unsupported Google Workspace mime type: {mime_type}")

        return ExportedDoc(
            file_id=file_id,
            name=meta["name"],
            web_view_link=meta.get("webViewLink", ""),
            modified_time=meta["modifiedTime"],
            text=text,
        )

    def _export_sheet(self, file_id: str) -> str:
        meta = self.sheets.spreadsheets().get(spreadsheetId=file_id).execute()
        parts = []
        for sheet in meta["sheets"]:
            title = sheet["properties"]["title"]
            values = (
                self.sheets.spreadsheets()
                .values()
                .get(spreadsheetId=file_id, range=title)
                .execute()
                .get("values", [])
            )
            rows = "\n".join("\t".join(str(cell) for cell in row) for row in values)
            parts.append(f"# Sheet: {title}\n{rows}")
        return "\n\n".join(parts)
