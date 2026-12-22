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

from tools import aarch32, aarch64, x86
from tools.arm import cpu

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


def arm_source(
    cache: Path,
    bundle: str,
    directory: str,
    prefix: Path,
    *files: str,
) -> Path:
    location = cache / bundle
    missing = {Path(f) for f in files if not (location / f).is_file()}
    if not location.exists() or missing:
        print(f"Downloading {bundle}")
        url = f"https://developer.arm.com/-/cdn-downloads/permalink/{directory}/{bundle}.tar.gz"
        with (
            tempfile.TemporaryDirectory(dir=cache) as tmp,
            fetch(url) as response,
            tarfile.open(fileobj=response, mode="r|*") as archive,
        ):
            extracted = Path(tmp) / "source"
            for entry in archive:
                if not entry.isfile() or not Path(entry.name).is_relative_to(prefix):
                    continue
                path = Path(entry.name).relative_to(prefix)
                if path in missing or (
                    not files and path.parent == Path(".") and path.suffix == ".xml"
                ):
                    archive.extract(entry, extracted, filter="data")
            if not location.exists():
                (extracted / prefix).rename(location)
            else:
                for file in missing:
                    target = location / file
                    target.parent.mkdir(parents=True, exist_ok=True)
                    (extracted / prefix / file).rename(target)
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
        re.findall(rb"ISA_A64_xml_A_profile_FAT-(\d{4}-\d\d)\.tar\.gz", page)
    ).decode()
    revisions["aarch32"] = max(
        re.findall(rb"ISA_AArch32_xml_A_profile-(\d{4}-\d\d)\.tar\.gz", page)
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
release = revisions["arm"]
isa = f"ISA_A64_xml_A_profile_FAT-{release}"
source = arm_source(
    cache,
    isa,
    "Exploration-Tools-A64-ISA/ISA_A64",
    Path(isa),
)
descriptions = arm_source(
    cache,
    f"AARCHMRS_OPENSOURCE_A_profile_FAT-{release}",
    "Exploration-Tools-OS-Machine-Readable-Data/AARCHMRS_BSD",
    Path("."),
    "Registers.json",
    "Features.json",
    "docs/notice.html",
)
destination = ROOT / "src/arm/generated"
destination.mkdir(parents=True, exist_ok=True)
cpu.generate(descriptions / "Features.json", destination / "mod.rs")
(destination / "NOTICE.html").write_bytes(
    (descriptions / "docs/notice.html").read_bytes()
)
aarch64.generate(
    source, descriptions / "Registers.json", ROOT / "src/aarch64/generated"
)
isa = f"ISA_AArch32_xml_A_profile-{revisions['aarch32']}"
source = arm_source(cache, isa, "Exploration-Tools-AArch32-ISA/ISA_AArch32", Path(isa))
aarch32.generate(
    source, descriptions / "Registers.json", ROOT / "src/aarch32/generated"
)
subprocess.run(["cargo", "fmt"], cwd=ROOT, check=True)
