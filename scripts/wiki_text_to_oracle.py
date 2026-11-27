#!/usr/bin/env python3
"""Convert a Wikimedia 2019 cache-t or cache-u TSV into oracleGeneral records.

Text (cache-t): relative_unix, hashed_host_path_query, response_size, time_firstbyte.
Upload (cache-u): relative_unix, hashed_path_query, image_type, response_size, time_firstbyte.
A zero response size is skipped. The hash is stored as a 64-bit two's-complement
id so a negative TSV value stays a distinct object.
"""

from __future__ import annotations

import json
import struct
import sys

RECORD = struct.Struct("<IQIq")
UINT64 = (1 << 64) - 1


def as_u64(value: int) -> int:
    if value < 0:
        return value & UINT64
    if value > UINT64:
        raise ValueError(f"object id {value} does not fit in 64 bits")
    return value


def convert(src, dst, limit: int = 0) -> dict:
    requests = 0
    skipped = 0
    request_bytes = 0
    unique_bytes = 0
    seen: set[int] = set()
    max_id = 0
    min_size = 0
    max_size = 0
    with open(dst, "wb") as out:
        for raw in src:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", "\t").split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                skipped += 1
                continue
            if parts[0] in ("relative_unix", "timestamp") or (
                len(parts) > 2 and parts[2] in ("image_type", "content_type")
            ):
                continue
            try:
                timestamp = int(float(parts[0]))
                object_id = as_u64(int(parts[1]))
                try:
                    size = int(float(parts[2]))
                except ValueError:
                    # Upload rows insert image_type before response_size.
                    if len(parts) < 4:
                        raise
                    size = int(float(parts[3]))
            except ValueError:
                skipped += 1
                continue
            if size <= 0:
                skipped += 1
                continue
            if size > 0xFFFFFFFF:
                raise SystemExit(f"size {size} does not fit in oracleGeneral")
            packed_id = object_id
            out.write(RECORD.pack(timestamp & 0xFFFFFFFF, packed_id, size, -1))
            if packed_id not in seen:
                seen.add(packed_id)
                unique_bytes += size
            requests += 1
            request_bytes += size
            if requests == 1 or size < min_size:
                min_size = size
            if size > max_size:
                max_size = size
            if packed_id > max_id:
                max_id = packed_id
            if limit > 0 and requests >= limit:
                break
    summary = {
        "requests": requests,
        "skipped": skipped,
        "request_bytes": request_bytes,
        "unique_objects": len(seen),
        "unique_bytes": unique_bytes,
        "max_id": max_id,
        "min_size": min_size,
        "max_size": max_size,
    }
    if requests == 0:
        raise SystemExit("no requests converted")
    return summary


def main() -> None:
    if len(sys.argv) not in (3, 4, 5):
        print("usage: wiki_text_to_oracle.py INPUT OUTPUT [STATS [LIMIT]]", file=sys.stderr)
        sys.exit(2)
    src_path, dst = sys.argv[1], sys.argv[2]
    stats_path = sys.argv[3] if len(sys.argv) >= 4 else ""
    limit = int(sys.argv[4]) if len(sys.argv) == 5 else 0
    src = sys.stdin if src_path == "-" else open(src_path, encoding="utf-8", errors="replace")
    try:
        summary = convert(src, dst, limit)
    finally:
        if src is not sys.stdin:
            src.close()
    text = json.dumps(summary)
    if stats_path:
        with open(stats_path, "w", encoding="ascii") as stats:
            stats.write(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
