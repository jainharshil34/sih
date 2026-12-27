"""Verify exported Android inference against the Python TCN and run core state checks."""

import argparse
from pathlib import Path
import struct
import subprocess

from scripts.prepare_android import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("build/android-check"))
    work = parser.parse_args().work
    assets = work / "assets"
    proof = export(assets, Path("artifacts/models/tcn_velocity.safetensors"),
                   Path("artifacts/maps/worcestershire.graphml.gz"))
    vectors = work / "parity.bin"
    with vectors.open("wb") as out:
        out.write(struct.pack(">i", len(proof["windows"])))
        for w, speed, var in zip(proof["windows"], proof["speed"], proof["logvar"]):
            out.write(struct.pack(">122f", *(v for channel in w for v in channel), speed, var))
    classes = work / "classes"
    classes.mkdir(parents=True, exist_ok=True)
    sources = sorted(Path("android/core/src").rglob("*.java"))
    subprocess.run(["javac", "--release", "8", "-d", str(classes), *map(str, sources)], check=True)
    subprocess.run(["java", "-cp", str(classes), "org.navresilient.core.CoreCheck",
                    str(assets / "velocity.bin"), str(assets / "roads.nvr.gz"), str(vectors)], check=True)


if __name__ == "__main__":
    main()
