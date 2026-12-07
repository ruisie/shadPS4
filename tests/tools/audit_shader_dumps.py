#!/usr/bin/env python3
"""Inspect captured SPIR-V binaries in a zip; not a substitute for spirv-val."""
import argparse
import struct
import zipfile


def audit(path, subgroup_size):
    shaders, malformed, out_of_range = 0, [], []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith(".spv"):
                continue
            shaders += 1
            data = archive.read(name)
            if len(data) < 20 or len(data) % 4:
                malformed.append((name, "invalid length"))
                continue
            words = struct.unpack("<%dI" % (len(data) // 4), data)
            if words[0] != 0x07230203:
                malformed.append((name, "invalid magic"))
                continue
            constants, accesses = {}, []
            pos = 5
            while pos < len(words):
                count, op = words[pos] >> 16, words[pos] & 0xFFFF
                if not count or pos + count > len(words):
                    malformed.append((name, pos))
                    break
                args = words[pos + 1:pos + count]
                if op == 43 and len(args) == 3:  # OpConstant, single literal word
                    constants[args[1]] = args[2]
                if op in (337, 345) and len(args) == 5:  # Broadcast and Shuffle
                    accesses.append((op, args[-1], pos))
                pos += count
            for op, lane_id, pos in accesses:
                if lane_id in constants and constants[lane_id] >= subgroup_size:
                    out_of_range.append((name, pos, op, constants[lane_id]))
    return shaders, malformed, out_of_range


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="+")
    parser.add_argument("--subgroup-size", type=int, required=True)
    args = parser.parse_args()
    if args.subgroup_size <= 0:
        parser.error("subgroup size must be positive")
    failed = False
    for path in args.archive:
        shaders, malformed, out_of_range = audit(path, args.subgroup_size)
        print(f"{path}: {shaders} modules, {len(malformed)} malformed, "
              f"{len(out_of_range)} constant out-of-range subgroup accesses")
        for issue in malformed + out_of_range:
            print(" ", issue)
        failed |= bool(malformed or out_of_range or not shaders)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
