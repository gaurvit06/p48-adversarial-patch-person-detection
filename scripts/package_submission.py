"""Assemble submission/: a clean repository export plus the ZIP the portal asks for.

    python scripts/package_submission.py --roll1 123 --roll2 456 --repo https://github.com/you/p48

ZIP contents: report PDF, GITHUB_LINK.txt, PPTX, results/. The repository export (submission/repo) holds only code,
configs, scripts, docs, result tables/logs/figures and the report; no data, checkpoints, virtualenvs or large files.
"""

import argparse
import shutil
import zipfile
from pathlib import Path

from download_patches import ensure_patches

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission"
SKIP_DIRS = {"__pycache__", ".venv", ".venv-cuda", ".git"}
CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".onnx"}
REPO_FILES = ["README.md", "run_all.sh", "requirements.txt", "pyproject.toml", ".gitignore", ".gitattributes"]
REPO_DIRS = ["src", "scripts", "docs", "results"]


def copy_tree(source: Path, target: Path) -> None:
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in relative.parts) or item.is_dir():
            continue
        if item.suffix.lower() in CHECKPOINT_SUFFIXES:
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roll1", default="ROLL1")
    parser.add_argument("--roll2", default="", help="Second roll number for a pair; omit for a solo submission")
    parser.add_argument("--repo", default="https://github.com/gaurvit06/p48-adversarial-patch-person-detection")
    parser.add_argument("--pptx", default=str(ROOT / "output/slides/P48_slides.pptx"))
    args = parser.parse_args()

    # Keep original report patches in the portal ZIP, while excluding them from the code export.
    ensure_patches(ROOT)

    repo = OUT / "repo"
    if OUT.exists():  # keep repo/.git so the pushed history survives repackaging
        for item in OUT.iterdir():
            if item.name != "repo":
                shutil.rmtree(item) if item.is_dir() else item.unlink()
        for item in repo.iterdir() if repo.exists() else []:
            if item.name != ".git":
                shutil.rmtree(item) if item.is_dir() else item.unlink()
    repo.mkdir(parents=True, exist_ok=True)
    for name in REPO_FILES:
        shutil.copyfile(ROOT / name, repo / name)
    for name in REPO_DIRS:
        copy_tree(ROOT / name, repo / name)
    (repo / "report").mkdir()
    for name in ("p48_report.tex", "p48_report.pdf", "cvpr.sty"):
        shutil.copyfile(ROOT / "report" / name, repo / "report" / name)
    big = [p for p in repo.rglob("*") if p.is_file() and p.stat().st_size > 20_000_000]
    if big:
        raise SystemExit(f"Files above 20 MB in the repository export: {big}")

    zip_path = OUT / (f"UCS532_P48_{args.roll1}_{args.roll2}.zip" if args.roll2 else f"UCS532_P48_{args.roll1}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "report/p48_report.pdf", "P48_report.pdf")
        archive.writestr("GITHUB_LINK.txt", args.repo + "\n")
        archive.write(args.pptx, "P48_slides.pptx")
        for item in (ROOT / "results").rglob("*"):
            if item.is_file():
                archive.write(item, "results/" + item.relative_to(ROOT / "results").as_posix())
    size = sum(p.stat().st_size for p in repo.rglob("*") if p.is_file())
    print(f"Repository export: {repo} ({size / 1e6:.1f} MB, {sum(1 for p in repo.rglob('*') if p.is_file())} files)")
    print(f"ZIP: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
