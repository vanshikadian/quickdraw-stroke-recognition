import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "quickdraw_raw_sample.ndjson"
LABELS = ("cat", "dog", "rabbit")
N_PER_LABEL = 3000
URL = "https://storage.googleapis.com/quickdraw_dataset/full/raw/{}.ndjson"


def download_sample():
    DATA.parent.mkdir(exist_ok=True)
    with open(DATA, "w", encoding="utf-8") as f:
        for label in LABELS:
            # full files are huge so just read the first 3000 lines
            with urlopen(URL.format(label), timeout=60) as r:
                for i, line in enumerate(r):
                    if i == N_PER_LABEL:
                        break
                    d = json.loads(line)
                    keep = {k: d[k] for k in ("key_id", "word", "recognized", "drawing")}
                    f.write(json.dumps(keep, separators=(",", ":")) + "\n")
            print(f"got {label}")


if __name__ == "__main__":
    if DATA.exists():
        print("data already there:", DATA)
    else:
        download_sample()
