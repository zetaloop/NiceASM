#!/usr/bin/env python

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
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
        print(f"Downloading AARCHMRS {release}", flush=True)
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

started = time.perf_counter()
revisions = json.loads(SOURCES.read_text())
cache = ROOT / "target" / "sources"
cache.mkdir(parents=True, exist_ok=True)

locations: dict[str, Path] = {}
for name in ("xed", "mbuild"):
    revision = revisions[name]
    location = cache / f"{name}-{revision}"
    if not location.exists():
        print(f"Downloading {name} {revision}", flush=True)
        archive = download(
            f"https://github.com/intelxed/{name}/archive/{revision}.tar.gz"
        )
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            with tarfile.open(fileobj=io.BytesIO(archive)) as source:
                source.extractall(temporary)
            (Path(temporary) / location.name).rename(location)
    locations[name] = location

arm = arm_source(cache, revisions["arm"])
print("Generating x86 tables", flush=True)
x86_start = time.perf_counter()
xed = locations["xed"]
mbuild = locations["mbuild"]
environment = dict(os.environ)
environment["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(mbuild), environment.get("PYTHONPATH", "")])
)
generated = ROOT / "src/x86/generated"
try:
    subprocess.run(
        [sys.executable, str(xed / "mfile.py"), "--compiler=clang", "just-prep"],
        cwd=xed,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
except subprocess.CalledProcessError as error:
    sys.stderr.buffer.write(error.stdout)
    raise

with contextlib.redirect_stdout(io.StringIO()) as log:
    try:
        encodings, mnemonics = x86.generate(xed, mbuild, generated)
    except Exception, SystemExit:
        sys.stderr.write(log.getvalue())
        raise
(generated / "LICENSE").write_text((xed / "LICENSE").read_text())
print(
    f"  x86       {encodings:4} encodings    {mnemonics:4} mnemonics    {time.perf_counter() - x86_start:.2f}s"
)
print("Generating Arm tables", flush=True)
subprocess.run(
    [
        "cargo",
        "run",
        "--quiet",
        "--locked",
        "--release",
        "--manifest-path",
        "tools/arm/Cargo.toml",
        "--",
        arm,
        "src",
    ],
    cwd=ROOT,
    check=True,
)
print("Formatting generated sources", flush=True)
subprocess.run(["cargo", "fmt"], cwd=ROOT, check=True)
print(f"Prepared in {time.perf_counter() - started:.2f}s")
