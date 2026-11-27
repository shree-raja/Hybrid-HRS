#!/usr/bin/env python3
"""Copy the first N positive-size oracleGeneral records.

Reads a binary oracleGeneral stream from a file or stdin. Stops as soon as
LIMIT requests are written, so a compressed 35 GB source can be truncated
after the prefix without being saved.
"""

from __future__ import annotations

import json
import struct
import sys

RECORD = struct.Struct("<IQIq")


def prefix(src, dst, limit: int) -> dict:
    requests = 0
    skipped = 0
    request_bytes = 0
    unique_bytes = 0
    seen: set[int] = set()
    leftover = b""
    with open(dst, "wb") as out:
        while requests < limit:
            blob = src.read(RECORD.size * 65536)
            if not blob:
                break
            data = leftover + blob
            usable = len(data) - (len(data) % RECORD.size)
            leftover = data[usable:]
            for timestamp, object_id, size, nxt in RECORD.iter_unpack(data[:usable]):
                if size == 0:
                    skipped += 1
                    continue
                out.write(RECORD.pack(timestamp, object_id, size, nxt))
                if object_id not in seen:
                    seen.add(object_id)
                    unique_bytes += size
                requests += 1
                request_bytes += size
                if requests >= limit:
                    break
    if leftover and requests < limit:
        raise SystemExit("trailing partial record")
    summary = {
        "requests": requests,
        "skipped_zero_size": skipped,
        "request_bytes": request_bytes,
        "unique_objects": len(seen),
        "unique_bytes": unique_bytes,
        "limit": limit,
    }
    if requests == 0:
        raise SystemExit("no requests in prefix")
    return summary


def main() -> None:
    if len(sys.argv) not in (4, 5):
        print("usage: oracle_prefix.py LIMIT INPUT OUTPUT [STATS]", file=sys.stderr)
        sys.exit(2)
    limit = int(sys.argv[1])
    src_path, dst = sys.argv[2], sys.argv[3]
    stats_path = sys.argv[4] if len(sys.argv) == 5 else ""
    if limit < 1:
        raise SystemExit("LIMIT must be positive")
    src = sys.stdin.buffer if src_path == "-" else open(src_path, "rb")
    try:
        summary = prefix(src, dst, limit)
    finally:
        if src is not sys.stdin.buffer:
            src.close()
    text = json.dumps(summary)
    if stats_path:
        with open(stats_path, "w", encoding="ascii") as stats:
            stats.write(text + "\n")
    print(text, flush=True)
    if summary["requests"] < limit:
        print(
            f"warning: only {summary['requests']} requests, wanted {limit}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
