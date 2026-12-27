#!/usr/bin/env python3
"""Follow the C++ README with release archives: unpack, find_package, build and run the full example."""
import argparse
import re
import subprocess
import tarfile
from pathlib import Path


def block(text: str, language: str) -> str:
    return re.search(rf"^```{language}\n(.*?)^```", text, re.S | re.M).group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="a new directory")
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    readme = (Path(__file__).resolve().parents[1] / "bindings/cpp/README.md").read_text(encoding="utf-8")
    example = block(readme.split("<summary>Full example</summary>", 1)[1], "cpp")
    cmake = block(readme, "cmake")
    for archive in args.archives:
        work = args.work.resolve() / archive.name
        app = work / "app"
        app.mkdir(parents=True)
        with tarfile.open(archive) as packed:
            packed.extractall(work / "unpacked")
        (prefix,) = (work / "unpacked").iterdir()
        (app / "main.cpp").write_text(example, encoding="utf-8")
        (app / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\nproject(application CXX)\nset(CMAKE_CXX_STANDARD 17)\n"
            f"add_executable(application main.cpp)\n{cmake}", encoding="utf-8")
        build = work / "build"
        subprocess.run(["cmake", "-S", app, "-B", build, f"-DCMAKE_PREFIX_PATH={prefix}"], check=True)
        subprocess.run(["cmake", "--build", build], check=True)
        result = subprocess.run([build / "application"], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
        if '"color"' not in result:
            raise SystemExit(f"{archive.name}: unexpected output {result!r}")
        print(f"{archive.name}: {result}", flush=True)


if __name__ == "__main__":
    main()
