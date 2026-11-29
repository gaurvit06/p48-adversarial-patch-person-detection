"""Fetch the exact report patches from a GitHub Release, verifying every SHA-256.

The repository contains code, logs, figures and tables; trained tensors live in
the release and the submission ZIP. Run once before an offline evaluation.
"""

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/patches/manifest.json"


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "P48-reproduction"})
    try:
        with urllib.request.urlopen(request, timeout=20) as source:
            return source.read()
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        # Some Windows networks reset Python's TLS connection to the release CDN.
        # System curl uses the platform's TLS stack; hashes are checked below either way.
        curl = shutil.which("curl")
        if curl is None:
            raise ConnectionError("Patch download failed. Download the release ZIP in a browser and use --archive PATH.") from error
        print("Retrying the public release download with system curl.")
        result = subprocess.run(
            [curl, "--fail", "--location", "--max-time", "30", "--retry", "1", "--silent", "--show-error", url],
            capture_output=True, timeout=75,
        )
        if result.returncode:
            raise ConnectionError("Patch download failed. Download the release ZIP in a browser and use --archive PATH.") from error
        return result.stdout


def ensure_patches(root: Path = ROOT, archive: Path | None = None, offline: bool = False) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    missing = []
    for relative, expected in manifest["files"].items():
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts or parts.parts[:2] != ("results", "patches"):
            raise ValueError(f"Invalid patch path in manifest: {relative}")
        target = root.joinpath(*parts.parts)
        if not target.is_file():
            missing.append(relative)
        elif digest(target.read_bytes()) != expected:
            raise ValueError(f"Existing patch fails SHA-256 verification: {target}. Move it aside before downloading the report patches.")
    if not missing:
        print(f"Verified all {len(manifest['files'])} report patches (SHA-256); no download needed.")
        return
    if archive is not None:
        payload = archive.read_bytes()
    elif offline:
        raise FileNotFoundError("Report patches are missing. Supply --archive PATH or download them before going offline.")
    else:
        print(f"Downloading original report patches: {manifest['url']}")
        payload = download(manifest["url"])
    if digest(payload) != manifest["sha256"]:
        raise ValueError("Patch archive fails SHA-256 verification; nothing was installed.")
    with zipfile.ZipFile(io.BytesIO(payload)) as bundle:
        # Validate all expected files before writing. Never extract arbitrary archive paths.
        patches = {name: bundle.read(name) for name in manifest["files"]}
        for name, data in patches.items():
            if digest(data) != manifest["files"][name]:
                raise ValueError(f"Archived patch fails SHA-256 verification: {name}")
    for name in missing:
        target = root.joinpath(*PurePosixPath(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".patch-", delete=False) as temporary:
            pending = Path(temporary.name)
            temporary.write(patches[name])
        try:
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    print(f"Installed {len(missing)} report patches; all SHA-256 hashes verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Destination repository root")
    parser.add_argument("--archive", type=Path, help="Use a previously downloaded release ZIP")
    parser.add_argument("--offline", action="store_true", help="Do not access the network")
    args = parser.parse_args()
    ensure_patches(args.root, args.archive, args.offline)


if __name__ == "__main__":
    main()
