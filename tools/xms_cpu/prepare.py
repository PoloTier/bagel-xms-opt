#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Materialize the fixed CPU implementation without changing the library sources."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def check(path, sha):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"unexpected source revision or local edit in {path}")


def prepare(out):
    if out.exists() or ROOT / "src" in out.parents or HERE in out.parents:
        raise ValueError("choose a new build directory outside src and tools/xms_cpu")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "cpu"
        stage.mkdir()
        for name, record in json.loads((HERE / "sources.json").read_text()).items():
            src = ROOT / record["source"]
            check(src, record["base_sha256"])
            shutil.copyfile(src, stage / name)
            subprocess.run(["git", "apply", "--no-index", "--whitespace=error",
                            str(HERE / (name + ".patch"))], cwd=stage, check=True)
            check(stage / name, record["result_sha256"])
        for name in ("cpu_mode.h", "driver.cc", "xr_gram.h", "xr_raw.h"):
            shutil.copyfile(HERE / name, stage / name)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory.resolve())
