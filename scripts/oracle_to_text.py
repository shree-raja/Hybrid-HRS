#!/usr/bin/env python3
"""Write oracleGeneral records as 'time id size' lines.

HR-Cache stores the object id in a 32-bit int. An id that does not fit is
replaced by a new dense id, first-seen order, and the same id is used for
every later request. That is a one-to-one rename, so hit ratios do not change.
The same text file is what libCacheSim, HR-Cache, and hrs_sim then read.
"""

import json
import struct
import sys

INT_MAX = 2_147_483_647
RECORD = struct.Struct("<IQIq")


def main() -> None:
    if len(sys.argv) != 3:
        print("usage: oracle_to_text.py INPUT OUTPUT", file=sys.stderr)
        sys.exit(2)
    src, dst = sys.argv[1], sys.argv[2]
    stream = sys.stdin.buffer if src == "-" else open(src, "rb")
    rename = {}
    next_id = 1
    requests = 0
    skipped = 0
    renamed = 0
    request_bytes = 0
    seen = set()
    unique_bytes = 0
    try:
        with open(dst, "w", encoding="ascii") as out:
            while True:
                blob = stream.read(RECORD.size * 65536)
                if not blob:
                    break
                if len(blob) % RECORD.size:
                    print("trailing partial record", file=sys.stderr)
                    sys.exit(1)
                for timestamp, object_id, size, _next in RECORD.iter_unpack(blob):
                    if size == 0:
                        skipped += 1
                        continue
                    if size > INT_MAX:
                        print(f"size {size} does not fit in HR-Cache's 32-bit field", file=sys.stderr)
                        sys.exit(1)
                    if object_id > INT_MAX:
                        mapped = rename.get(object_id)
                        if mapped is None:
                            if next_id > INT_MAX:
                                print("ran out of 32-bit ids", file=sys.stderr)
                                sys.exit(1)
                            mapped = next_id
                            rename[object_id] = mapped
                            next_id += 1
                        renamed += 1
                        object_id = mapped
                    if object_id not in seen:
                        seen.add(object_id)
                        unique_bytes += size
                    out.write(f"{timestamp} {object_id} {size}\n")
                    requests += 1
                    request_bytes += size
    finally:
        if stream is not sys.stdin.buffer:
            stream.close()
    summary = {
        "requests": requests,
        "skipped_zero_size": skipped,
        "renamed_requests": renamed,
        "renamed_ids": len(rename),
        "request_bytes": request_bytes,
        "unique_objects": len(seen),
        "unique_bytes": unique_bytes,
    }
    print(json.dumps(summary))
    if requests == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
