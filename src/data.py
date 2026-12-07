"""Load the original UCI credit-card data or a local XLS/CSV export."""
from pathlib import Path
from io import BytesIO
from urllib.request import Request, urlopen
from zipfile import ZipFile
import hashlib

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default%2Bof%2Bcredit%2Bcard%2Bclients.zip"
)
XLS_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
REQUIRED = {"ID", "LIMIT_BAL", "AGE", "EDUCATION", "PAY_0"}


def read_local(path):
    """Accept an Excel original, a normal CSV, or a two-header-row export."""
    path = Path(path)
    reader = pd.read_excel if path.suffix.lower() in {".xls", ".xlsx"} else pd.read_csv
    for header in (0, 1):
        frame = reader(path, header=header)
        frame.columns = frame.columns.astype(str).str.strip()
        if REQUIRED.issubset(frame.columns):
            frame = frame.rename(columns={"default payment next month": "DEFAULT"})
            if "DEFAULT" not in frame:
                raise ValueError("No next-month default target column was found.")
            return frame
    raise ValueError("Column names not recognized. Supply the UCI original XLS or a CSV export.")


def load_data(path=None):
    """Use a supplied local file; otherwise cache and verify the official XLS."""
    if path is not None:
        return read_local(path)
    cache = ROOT / "data" / "credit_default.xls"
    if not cache.exists():
        request = Request(DATA_URL, headers={"User-Agent": "credit-default-academic-project"})
        with urlopen(request, timeout=60) as response:
            payload = response.read()
        with ZipFile(BytesIO(payload)) as archive:
            filename = next(name for name in archive.namelist() if name.lower().endswith(".xls"))
            contents = archive.read(filename)
        if hashlib.sha256(contents).hexdigest() != XLS_SHA256:
            raise ValueError("The downloaded dataset differs from the verified UCI original.")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(contents)
    if hashlib.sha256(cache.read_bytes()).hexdigest() != XLS_SHA256:
        raise ValueError("The cached dataset checksum failed. Supply a verified local file.")
    return read_local(cache)
