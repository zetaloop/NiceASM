#!/usr/bin/env python

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from http.client import HTTPResponse
from pathlib import Path

from tools import x86

ROOT = Path(__file__).parent
SOURCES = ROOT / "sources.json"
sys.argv[0] = str(Path(sys.argv[0]).absolute())


def fetch(url: str) -> HTTPResponse:
    request = urllib.request.Request(
        url, headers={"User-Agent": "NiceASM (https://github.com/zetaloop/NiceASM)"}
    )
    return urllib.request.urlopen(request)


def download(url: str) -> bytes:
    with fetch(url) as response:
        return response.read()


def arm_source(cache: Path, release: str) -> Path:
    bundle = f"AARCHMRS_OPENSOURCE_A_profile_FAT-{release}"
    location = cache / bundle
    files = ("Instructions.json", "Registers.json", "Features.json", "docs/notice.html")
    missing = {Path(name) for name in files if not (location / name).is_file()}
    if missing:
        print(f"Downloading {bundle}")
        url = f"https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-OS-Machine-Readable-Data/AARCHMRS_BSD/{bundle}.tar.gz"
        with (
            tempfile.TemporaryDirectory(dir=cache) as tmp,
            fetch(url) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            for entry in archive:
                if entry.isfile() and Path(entry.name) in missing:
                    archive.extract(entry, tmp, filter="data")
            for file in missing:
                target = location / file
                target.parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / file).rename(target)
    return location


parser = argparse.ArgumentParser(description="Prepare instruction definitions")
parser.add_argument("--update", action="store_true", help="Update source revisions")
args = parser.parse_args()

if args.update:
    revisions = {
        name: json.loads(
            download(f"https://api.github.com/repos/intelxed/{name}/commits/HEAD")
        )["sha"]
        for name in ("xed", "mbuild")
    }
    page = download("https://support.arm.com/architectures/a-profile-architecture")
    revisions["arm"] = max(
        re.findall(rb"AARCHMRS_OPENSOURCE_A_profile_FAT-(\d{4}-\d\d)\.tar\.gz", page)
    ).decode()
    SOURCES.write_text(json.dumps(revisions, indent=2) + "\n")

revisions = json.loads(SOURCES.read_text())
cache = ROOT / "target" / "sources"
cache.mkdir(parents=True, exist_ok=True)

locations: dict[str, Path] = {}
for name in ("xed", "mbuild"):
    revision = revisions[name]
    location = cache / f"{name}-{revision}"
    if not location.exists():
        print(f"Downloading {name} {revision}")
        archive = download(
            f"https://github.com/intelxed/{name}/archive/{revision}.tar.gz"
        )
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            with tarfile.open(fileobj=io.BytesIO(archive)) as source:
                source.extractall(temporary)
            (Path(temporary) / location.name).rename(location)
    locations[name] = location

xed = locations["xed"]
mbuild = locations["mbuild"]
environment = dict(os.environ)
environment["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(mbuild), environment.get("PYTHONPATH", "")])
)
subprocess.run(
    [sys.executable, str(xed / "mfile.py"), "--compiler=clang", "just-prep"],
    cwd=xed,
    env=environment,
    check=True,
)
generated = ROOT / "src/x86/generated"
x86.generate(xed, mbuild, generated)
(generated / "LICENSE").write_text((xed / "LICENSE").read_text())
subprocess.run(
    [
        "cargo",
        "run",
        "--locked",
        "--release",
        "--manifest-path",
        "tools/arm-model/Cargo.toml",
        "--",
        arm_source(cache, revisions["arm"]),
        "src",
    ],
    cwd=ROOT,
    check=True,
)
subprocess.run(["cargo", "fmt"], cwd=ROOT, check=True)
