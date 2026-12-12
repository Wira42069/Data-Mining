"""
Stage 0 - Get the data.

Downloads Telco_customer_churn.xlsx from the public Kaggle page into data/raw/.
We do not re-host the file (its licence does not clearly allow redistribution),
so every user fetches it from the original source.

Input : internet access
Output: data/raw/Telco_customer_churn.xlsx

If the automatic download fails (Kaggle sometimes asks for a login), download
the file by hand from the link printed below and place it in data/raw/.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config


def main() -> None:
    target = config.RAW_DATA_PATH
    if target.exists():
        print(f"Already present: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading from {config.DATASET_URL} ...")
    try:
        with urllib.request.urlopen(config.DATASET_DOWNLOAD_URL, timeout=120) as resp:
            payload = resp.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            with zf.open("Telco_customer_churn.xlsx") as src, open(target, "wb") as dst:
                dst.write(src.read())
        print(f"Saved {target} ({target.stat().st_size:,} bytes)")
    except Exception as exc:  # network errors, login walls, changed archive layout
        print(f"Automatic download failed: {exc}")
        print(f"Please download the file manually from {config.DATASET_URL}")
        print(f"and save it as {target}")
        sys.exit(1)


if __name__ == "__main__":
    main()
