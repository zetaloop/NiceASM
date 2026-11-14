#!/usr/bin/env python

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from tools.x86 import generate

ROOT = Path(__file__).parent
SOURCES = ROOT / "sources.json"
sys.argv[0] = str(Path(sys.argv[0]).absolute())


def download(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "niceasm (https://github.com/zetaloop/niceasm)"}
    )
    with urllib.request.urlopen(request) as response:
        return response.read()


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
    SOURCES.write_text(json.dumps(revisions, indent=2) + "\n")

revisions = json.loads(SOURCES.read_text())
cache = ROOT / "target" / "sources"
cache.mkdir(parents=True, exist_ok=True)

locations: dict[str, Path] = {}
for name, revision in revisions.items():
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
subprocess.run(["cargo", "fmt"], cwd=ROOT, check=True)
