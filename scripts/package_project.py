"""Assemble the local handoff from source, the report, and aggregate evidence only."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output"
REPORT = OUTPUT / "pdf/person_detector_robustness.pdf"
STUDY_FILES = (
    "coco/table.md",
    "coco/analysis.md",
    "openimages/table.md",
    "openimages/run.json",
    "inria_local/table.md",
    "inria_local/run.json",
    "yolov8s/table.md",
    "yolov8s/uncertainty.md",
    "yolo_scaling/table.md",
    "yolo_upgrade/table.md",
    "yolo_upgrade/locked_selection.json",
)


def main():
    if not REPORT.is_file():
        raise FileNotFoundError("Build and review the final PDF first.")
    filename = OUTPUT / "p48-detector-robustness.zip"
    temporary = filename.with_suffix(".tmp")
    source = [
        ROOT / name for name in ("README.md", ".gitignore", "pyproject.toml", "requirements.txt")
    ]
    source.extend(sorted((ROOT / "src").rglob("*.py")))
    source.extend(sorted((ROOT / "scripts").glob("*.py")))
    source.extend(sorted((ROOT / "docs").glob("*.md")))
    source.extend([ROOT / "report/person_detector_robustness.tex", ROOT / "report/cvpr.sty"])
    for name in ("numbers.tex", "main_table.tex", "jpeg_effects.pdf", "occlusion_severity.pdf"):
        source.append(ROOT / "report/generated" / name)
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in source:
            archive.write(path, path.relative_to(ROOT))
        for name in STUDY_FILES:
            archive.write(ROOT / "runs" / name, Path("results_summary") / name)
        archive.write(REPORT, Path("report") / REPORT.name)
    with ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC check failed.")
        for name in archive.namelist():
            path = Path(name)
            if path.parts[0] in {"data", "weights", "runs", ".venv", "tmp"} or path.suffix in {".pt", ".pth", ".jpg", ".png", ".zip"}:
                raise ValueError(f"Unexpected file in handoff: {name}")
        print(f"Verified {len(archive.namelist())} files with no datasets or checkpoints.")
    temporary.replace(filename)
    print(filename)


if __name__ == "__main__":
    main()
