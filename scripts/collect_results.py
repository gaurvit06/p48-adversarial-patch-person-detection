"""Collect tables, metrics, logs and figures, plus local-only patch tensors for the submission ZIP.

The .pt tensors remain ignored by Git and are distributed through the patch release.
"""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/patch"
OUT = ROOT / "results"
PATCHES = ("yolo_s48", "yolo_s1", "yolo_s2", "yolo_person", "frcnn_s48")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name in ("table.md", "metrics.json", "run.json", "examples.png", "eval.log", "sanity.txt"):
        if (RUNS / "final" / name).is_file():
            (OUT / "final").mkdir(exist_ok=True)
            shutil.copyfile(RUNS / "final" / name, OUT / "final" / name)
    for name in PATCHES:
        source = RUNS / name
        if not source.is_dir():
            continue
        (OUT / "patches" / name).mkdir(parents=True, exist_ok=True)
        for item in ("patch.pt", "patch.png", "history.json", "run.json", "train.log"):
            if (source / item).is_file():
                shutil.copyfile(source / item, OUT / "patches" / name / item)
    print("Collected into", OUT)


if __name__ == "__main__":
    main()
