#!/usr/bin/env python3

import argparse
import json
import random
import re
import struct
from pathlib import Path


class GGUFReader:
    def __init__(self, path):
        self.handle = path.open("rb")

    def read(self, fmt):
        size = struct.calcsize("<" + fmt)
        data = self.handle.read(size)
        if len(data) != size:
            raise ValueError("unexpected end of GGUF file")
        return struct.unpack("<" + fmt, data)

    def string(self):
        length = self.read("Q")[0]
        data = self.handle.read(length)
        if len(data) != length:
            raise ValueError("unexpected end of GGUF string")
        return data.decode("utf-8")

    def value(self, value_type):
        formats = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if value_type in formats:
            return self.read(formats[value_type])[0]
        if value_type == 8:
            return self.string()
        if value_type == 9:
            element_type, count = self.read("IQ")
            for _ in range(count):
                self.value(element_type)
            return None
        raise ValueError(f"unsupported GGUF metadata type {value_type}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, default=8, choices=[8])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.experts <= 0:
        parser.error("--experts must be positive")

    reader = GGUFReader(args.model)
    with reader.handle:
        if reader.handle.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version, tensor_count, metadata_count = reader.read("IQQ")
        if version != 3:
            raise ValueError(f"unsupported GGUF version {version}")
        alignment = 32
        for _ in range(metadata_count):
            key = reader.string()
            value_type = reader.read("I")[0]
            value = reader.value(value_type)
            if key == "general.alignment":
                alignment = value

        tensors = {}
        for _ in range(tensor_count):
            name = reader.string()
            dimension_count = reader.read("I")[0]
            dimensions = reader.read("Q" * dimension_count)
            tensor_type = reader.read("I")[0]
            offset = reader.read("Q")[0]
            tensors[name] = (dimensions, tensor_type, offset)
        data_offset = (reader.handle.tell() + alignment - 1) // alignment * alignment

    kind_order = {"gate": 0, "up": 1, "down": 2}
    selected = []
    pattern = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
    for name, (dimensions, tensor_type, offset) in tensors.items():
        match = pattern.fullmatch(name)
        if not match:
            continue
        if tensor_type != 8 or len(dimensions) != 3:
            raise ValueError(f"{name} is not a three-dimensional Q8_0 expert tensor")
        layer = int(match[1])
        kind = match[2]
        selected.append((layer, kind_order[kind], name, dimensions, offset))
    selected.sort()
    if not selected:
        raise ValueError("no gate/up/down expert tensors found")

    rng = random.Random(args.seed)
    rows = []
    active_bytes = 0
    total_macs = 0
    for layer, _, name, dimensions, offset in selected:
        reduction, output_rows, expert_count = dimensions
        if reduction % 32 or args.experts > expert_count:
            raise ValueError(f"unsupported dimensions for {name}: {dimensions}")
        expert_ids = sorted(rng.sample(range(expert_count), args.experts))
        row_bytes = reduction // 32 * 34
        active_bytes += row_bytes * output_rows * args.experts
        total_macs += reduction * output_rows * args.experts
        rows.append((data_offset + offset, reduction, output_rows, expert_ids))

    with args.output.open("w") as handle:
        handle.write(f"{len(rows)}\n")
        for offset, reduction, output_rows, expert_ids in rows:
            ids = " ".join(str(value) for value in expert_ids)
            handle.write(f"{offset} {reduction} {output_rows} {ids}\n")

    print(json.dumps({
        "output": str(args.output),
        "projections": len(rows),
        "experts_per_projection": args.experts,
        "active_bytes": active_bytes,
        "total_macs": total_macs,
        "seed": args.seed,
    }, indent=2))


if __name__ == "__main__":
    main()
