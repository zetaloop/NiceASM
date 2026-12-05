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

from tools import aarch64
from tools.x86 import generate

ROOT = Path(__file__).parent
SOURCES = ROOT / "sources.json"
sys.argv[0] = str(Path(sys.argv[0]).absolute())


def fetch(url: str) -> HTTPResponse:
    request = urllib.request.Request(
        url, headers={"User-Agent": "niceasm (https://github.com/zetaloop/niceasm)"}
    )
    return urllib.request.urlopen(request)


def download(url: str) -> bytes:
    with fetch(url) as response:
        return response.read()


def arm_release() -> str:
    page = download("https://support.arm.com/architectures/a-profile-architecture")
    return max(
        re.findall(rb"ISA_A64_xml_A_profile_FAT-(\d{4}-\d\d)\.tar\.gz", page)
    ).decode()


def arm_source(cache: Path, release: str) -> Path:
    bundle = f"ISA_A64_xml_A_profile_FAT-{release}"
    location = cache / bundle
    if not location.exists():
        print(f"Downloading {bundle}")
        url = f"https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/{bundle}.tar.gz"
        with (
            tempfile.TemporaryDirectory(dir=cache) as tmp,
            fetch(url) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            for entry in archive:
                path = Path(entry.name)
                if (
                    entry.isfile()
                    and path.parent == Path(bundle)
                    and path.suffix == ".xml"
                ):
                    archive.extract(entry, tmp, filter="data")
            (Path(tmp) / bundle).rename(location)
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
    revisions["arm"] = arm_release()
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
generate(xed, mbuild, generated)
(generated / "LICENSE").write_text((xed / "LICENSE").read_text())
aarch64.generate(arm_source(cache, revisions["arm"]), ROOT / "src/aarch64/generated")
subprocess.run(["cargo", "fmt"], cwd=ROOT, check=True)
