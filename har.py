"""Load official UCI HAR splits and summarize sensor windows."""
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "uci-har.npz"
RESULTS = ROOT / "results"
URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
ACTIVITIES = ("Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Lying down")
CHANNELS = tuple(f"{sensor}_{axis}" for sensor in ("total_acc", "body_acc", "body_gyro") for axis in "xyz")


def prepare_data(archive=None):
    """Read the expected files directly from the archive without extracting paths."""
    if archive is None:
        with urlopen(URL, timeout=60) as response:
            archive = BytesIO(response.read())
    with ZipFile(archive) as outer:
        nested = next((name for name in outer.namelist() if name.lower().endswith(".zip")), None)
        if nested:
            with ZipFile(BytesIO(outer.read(nested))) as inner:
                arrays = read_splits(inner)
        else:
            arrays = read_splits(outer)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA, **arrays)


def read_splits(archive):
    names = archive.namelist()

    def read(suffix, dtype):
        member = next((name for name in names if name == suffix or name.endswith("/" + suffix)), None)
        if member is None:
            raise ValueError(f"UCI HAR archive is missing {suffix}")
        return np.loadtxt(BytesIO(archive.read(member)), dtype=dtype)

    arrays = {}
    for split in ("train", "test"):
        arrays[f"x_{split}"] = np.stack([
            read(f"{split}/Inertial Signals/{channel}_{split}.txt", np.float32)
            for channel in CHANNELS
        ], axis=1)
        arrays[f"y_{split}"] = read(f"{split}/y_{split}.txt", np.int64) - 1
        arrays[f"subject_{split}"] = read(f"{split}/subject_{split}.txt", np.int64)
    return arrays


def summary_features(windows):
    return np.concatenate([
        windows.mean(axis=2), windows.std(axis=2),
        windows.min(axis=2), windows.max(axis=2),
    ], axis=1)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare the UCI HAR dataset.")
    parser.add_argument("--archive", type=Path, help="Use an already downloaded UCI ZIP.")
    args = parser.parse_args()
    prepare_data(args.archive)
    print(f"Dataset saved to {DATA}")
