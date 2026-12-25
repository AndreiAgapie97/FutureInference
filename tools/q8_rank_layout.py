#!/usr/bin/env python3

import argparse
import json
import re
from pathlib import Path

from gguf_expert_layout import GGUFReader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="*")
    args = parser.parse_args()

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

    selected_layers = set(args.layers) if args.layers is not None else None
    pattern = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")
    rows = []
    for name, (dimensions, tensor_type, offset) in tensors.items():
        match = pattern.fullmatch(name)
        if not match:
            continue
        layer = int(match.group(1))
        if selected_layers is not None and layer not in selected_layers:
            continue
        if tensor_type != 8 or len(dimensions) != 3:
            raise ValueError(f"{name} is not a three-dimensional Q8_0 expert tensor")
        reduction, output_rows, experts = dimensions
        rows.append((name, data_offset + offset, reduction, output_rows, experts))
    rows.sort()
    if not rows:
        raise ValueError("no matching Q8_0 expert tensors found")

    with args.output.open("w") as handle:
        handle.write(f"{len(rows)}\n")
        for name, offset, reduction, output_rows, experts in rows:
            handle.write(f"{name} {offset} {reduction} {output_rows} {experts}\n")

    print(json.dumps({
        "output": str(args.output),
        "projections": len(rows),
        "layers": sorted({int(re.match(r"blk\.(\d+)", row[0]).group(1)) for row in rows}),
    }, indent=2))


if __name__ == "__main__":
    main()
