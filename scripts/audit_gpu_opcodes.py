#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

"""Inventory GCN declarations and check that both IR ledgers cover the current opcode set."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "src/shader_recompiler"
FRONTEND = SHADERS / "frontend"
AUDIT = ROOT / "docs/gpu_gcn_opcode_audit.csv"


def declared_gcn_opcodes():
    text = (FRONTEND / "opcodes.h").read_text()
    body = re.search(r"enum class Opcode : u32 \{(.*?)\n\};", text, re.S).group(1)
    for declaration in re.sub(r"//[^\n]*", "", body).strip().rstrip(",").split(","):
        match = re.fullmatch(
            r"\s*(\w+)\s*=\s*(\d+)\s*\+\s*\(u32\)OpcodeMap::OP_MAP_(\w+)\s*",
            declaration,
        )
        if match is None:
            raise ValueError(f"Unrecognized GCN declaration: {declaration.strip()}")
        name, opcode, encoding = match.groups()
        yield name, encoding, int(opcode)


def decoder_formats():
    text = re.sub(r"//[^\n]*", "", (FRONTEND / "format.cpp").read_text())
    tables = {}
    for size, encoding, body in re.findall(
        r"array<InstFormat, (\d+)> InstructionFormat(\w+) = (.*?);", text, re.S
    ):
        slots = re.findall(r"\{([^{}]*)\}", body)
        if len(slots) > int(size):
            raise ValueError(f"Too many decoder entries in {encoding}")
        tables[encoding] = slots
    return tables


def find_cases(paths, pattern=r"\bcase Opcode::(\w+)\s*:"):
    locations = defaultdict(set)
    for path in paths:
        source = re.sub(r"//[^\n]*|/\*.*?\*/", "", path.read_text(), flags=re.S)
        for name in re.findall(pattern, source):
            locations[name].add(path.relative_to(ROOT).as_posix())
    return locations


def make_rows():
    names_by_opcode = defaultdict(list)
    declarations = list(declared_gcn_opcodes())
    for name, encoding, opcode in declarations:
        names_by_opcode[encoding, opcode].append(name)

    formats = decoder_formats()
    native = find_cases([
        *sorted((FRONTEND / "translate").glob("*.cpp")),
        FRONTEND / "structured_control_flow.cpp",
    ])
    # Export instructions dispatch through their category entry point rather
    # than an opcode switch; keep that real native lowering visible in the
    # ledger instead of reporting EXP as an unimplemented case.
    native["EXP"].add("src/shader_recompiler/frontend/translate/export.cpp")
    virtual_path = SHADERS / "virtual_gcn_compiler.h"
    program = virtual_path.read_text().split("CompileResult CompileVirtualProgram(", 1)[1]
    virtual_cases = set(re.findall(r"\bcase Opcode::(\w+)\s*:", program))
    named_tests = find_cases(
        sorted((ROOT / "tests/gcn").glob("*.cpp")), r"\bOpcode::(\w+)\b"
    )

    rows = []
    for name, encoding, opcode in declarations:
        aliases = names_by_opcode[encoding, opcode]
        slots = formats[encoding]
        slot = slots[opcode] if opcode < len(slots) else ""
        category_match = re.search(r"\bInstCategory::(\w+)", slot)
        rows.append({
            "opcode": name,
            "encoding": encoding,
            "encoded_value": opcode,
            "decoder_category": category_match.group(1) if category_match else "",
            "encoding_aliases": " ".join(alias for alias in aliases if alias != name),
            "native_case_files": " ".join(sorted(set().union(*(native[a] for a in aliases)))),
            "virtual_compile_case": "yes" if virtual_cases.intersection(aliases) else "",
            "test_enum_references": " ".join(sorted(named_tests[name])),
        })
    return rows


def check_ir_ledgers():
    declared = re.findall(r"^OPCODE\(\s*(\w+)\s*,", (SHADERS / "ir/opcodes.inc").read_text(), re.M)
    if len(declared) != len(set(declared)):
        raise ValueError("Duplicate IR opcode declarations")
    expected = set(declared)
    for name in ("gpu_ir_opcode_audit.csv", "gpu_ir_operation_contracts.csv"):
        with (ROOT / "docs" / name).open(newline="") as file:
            actual = [r["opcode"] for r in csv.DictReader(file)]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise ValueError(f"{name}: missing {sorted(expected - set(actual))}; "
                             f"extra {sorted(set(actual) - expected)}; "
                             f"duplicates {len(actual) - len(set(actual))}")
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the committed GCN inventory")
    args = parser.parse_args()
    ir_count = check_ir_ledgers()
    rows = make_rows()
    if args.check:
        with AUDIT.open(newline="") as file:
            actual = list(csv.DictReader(file))
        expected = [{key: str(value) for key, value in row.items()} for row in rows]
        if actual != expected:
            print(f"{AUDIT.name} is stale. Run {Path(__file__).name} to regenerate it.",
                  file=sys.stderr)
            return 1
    else:
        with AUDIT.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    mapped = sum(bool(row["decoder_category"]) for row in rows)
    virtual = sum(row["virtual_compile_case"] == "yes" for row in rows)
    print(f"{ir_count} IR opcodes in both ledgers; {len(rows)} GCN declarations; "
          f"{mapped} with decoder format rows; {virtual} with virtual compiler cases.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
