#!/usr/bin/env python3
"""Check that the thread-locals of the built Linux wheels stay small.

Python loads the extension after start-up, and the allocator needs its
thread-locals at a fixed place. So glibc must put all thread-locals of the
module into the little room it keeps for this: about 1.6 KB for the whole
process. If they don't fit, `import glrmask` fails with "cannot allocate memory
in static TLS block". Rust programs and tests never notice.

When this check fails, look for a new `thread_local!` that holds a large value:
keep only a pointer there, and put the value itself in a `Box`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import zipfile

LIMIT = 1_280
PT_TLS = 7


def thread_local_bytes(module: bytes) -> int | None:
    """The size of the thread-local segment. `None` if this is no 64-bit ELF."""
    if module[:6] != b"\x7fELF\x02\x01":
        return None
    (table,) = struct.unpack_from("<Q", module, 32)
    entry_size, count = struct.unpack_from("<HH", module, 54)
    for index in range(count):
        entry = struct.unpack_from("<IIQQQQQQ", module, table + index * entry_size)
        if entry[0] == PT_TLS:
            return entry[6]
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=LIMIT)
    args = parser.parse_args()

    checked = 0
    too_large = []
    for wheel in sorted(args.directory.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            for name in archive.namelist():
                if not name.endswith(".so"):
                    continue
                size = thread_local_bytes(archive.read(name))
                if size is None:
                    continue
                checked += 1
                print(f"{wheel.name}: {name} has {size} bytes of thread-locals")
                if size > args.limit:
                    too_large.append(name)
    if checked == 0:
        raise SystemExit(f"no Linux module found in {args.directory}")
    if too_large:
        raise SystemExit(
            f"{', '.join(too_large)}: more than {args.limit} bytes of thread-locals. glibc keeps "
            "about 1.6 KB for the thread-locals of everything that a process loads late, so "
            "`import glrmask` may fail with \"cannot allocate memory in static TLS block\". Look "
            "for a new `thread_local!` that holds a large value, keep only a pointer there and "
            "put the value itself in a Box."
        )


if __name__ == "__main__":
    main()
