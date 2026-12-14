"""Fetch the preprocessed ADRec splits and verify them against the project catalog."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from src.data.catalog import CATALOG
from src.data.load import dataset_summary, load_dataset


def verify(path, spec):
    data = load_dataset(path, spec["sha256"])
    if dataset_summary(data) != spec["summary"]:
        raise ValueError("Dataset counts differ from configs/datasets.json")


def fetch(path, spec):
    if path.exists():
        verify(path, spec)
        return "Verified existing"

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "dataset.pkl"
        with urlopen(spec["source_url"], timeout=60) as response, pending.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify(pending, spec)
        # Publish only verified bytes, without overwriting a concurrently created file.
        os.link(pending, path)
    return "Downloaded and verified"


def main():
    datasets = json.loads(CATALOG.read_text())["datasets"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=datasets, help="Default: all datasets")
    parser.add_argument("--output-dir", type=Path, default=CATALOG.parents[1] / "data")
    args = parser.parse_args()
    for name in ([args.dataset] if args.dataset else datasets):
        path = args.output_dir / name / "dataset.pkl"
        try:
            status = fetch(path, datasets[name])
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{name}: {exc}. No file replaced at {path}.\n")
        print(f"{status}: {path}")


if __name__ == "__main__":
    main()
