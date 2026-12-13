"""Prepare one routed expert and compare its hidden and output vectors."""
import argparse
import array
import math
import random
import struct
from pathlib import Path

TYPES = {"IQ2_XXS": (16, 66), "IQ2_XS": (17, 74), "IQ1_M": (29, 56)}
ROLES = ("gate", "up", "down")


def write_fixture(dst, dim, ff, gate, down, limit, seed, matrices):
    dst.mkdir(parents=True, exist_ok=False)
    (dst / "expert.txt").write_text(f"{dim} {ff} {TYPES[gate][0]} {TYPES[down][0]} {limit}\n")
    for role, matrix in zip(ROLES, matrices, strict=True):
        (dst / f"{role}.bin").write_bytes(matrix)
    rng = random.Random(seed)
    values = [rng.uniform(-1, 1) for _ in range(dim)]
    (dst / "input.f32").write_bytes(struct.pack(f"<{dim}f", *values))


def extract(args):
    config = dict(line.split(" ", 1) for line in (args.pack / "ds4.txt").read_text().splitlines() if " " in line)
    dim, ff = int(config["hidden_size"]), int(config["moe_intermediate_size"])
    names = [f"layers.{args.layer}.ffn.experts.{args.expert}.w{role}.weight" for role in (1, 3, 2)]
    index, shards = {}, {}
    for line in (args.pack / "tensors.txt").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] == "file":
            shards[int(fields[1])] = fields[2]
        if len(fields) == 8 and fields[0] == "t" and fields[1] in names:
            index[fields[1]] = (fields[2], *map(int, fields[3:]))
    matrices, types = [], []
    for i, name in enumerate(names):
        fmt, shard, offset, length, rows, cols = index[name]
        shape = (dim, ff) if i == 2 else (ff, dim)
        if (rows, cols) != shape or length != rows * cols // 256 * TYPES[fmt][1]:
            raise ValueError(f"{name}: inconsistent pack dimensions")
        model_dir = args.model.resolve()
        path = (model_dir / shards[shard]).resolve()
        if not path.is_relative_to(model_dir):
            raise ValueError(f"expert shard outside model directory: {path}")
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"{name}: incomplete shard")
        matrices.append(data)
        types.append(fmt)
    if types[0] != types[1]:
        raise ValueError("this probe expects gate and up of the same type")
    write_fixture(args.dst, dim, ff, types[0], types[2], config["swiglu_limit"], args.seed, matrices)
    print(f"layer {args.layer} expert {args.expert} types {types} dims {dim}x{ff} seed {args.seed}")


def synthetic(args):
    dim, ff = 512, 256
    rng = random.Random(args.seed)
    matrices = []
    for fmt in (args.gate, args.gate, args.down):
        size = TYPES[fmt][1]
        data = bytearray(rng.randbytes(dim * ff // 256 * size))
        for start in range(0, len(data), size):
            # A finite, nonzero half scale, alternating signs; keep the sub-scales random.
            bits = rng.choice((0x0800, 0xA000, 0x1400, 0x1800))
            if fmt == "IQ1_M":
                for j in range(4):
                    pos = start + 49 + 2 * j
                    data[pos] = (data[pos] & 15) | (((bits >> (4 * j)) & 15) << 4)
            else:
                struct.pack_into("<H", data, start, bits)
        matrices.append(data)
    write_fixture(args.dst, dim, ff, args.gate, args.down, 10.0, args.seed, matrices)


def compare(args):
    for suffix in (".hidden", ""):
        def read(path):
            values = array.array("f")
            values.frombytes(Path(str(path) + suffix).read_bytes())
            return values
        ref, result = read(args.reference), read(args.result)
        if len(ref) != len(result) or not ref or not all(math.isfinite(x) for v in (ref, result) for x in v):
            raise ValueError("invalid result dimensions or nonfinite values")
        errors = [abs(a-b) for a, b in zip(ref, result)]
        peak = max(map(abs, ref))
        if peak == 0:
            raise ValueError("degenerate reference")
        rel_l2 = math.sqrt(sum(x*x for x in errors) / sum(x*x for x in ref))
        max_peak = max(errors) / peak
        print(f"{suffix or 'down'} n={len(ref)} rel_l2={rel_l2:.8g} max_abs={max(errors):.8g} max_over_peak={max_peak:.8g}")
        # Hidden is before the second quantization. One changed int8 rounding
        # decision can affect many elements of the down projection.
        limits = (1e-5, 2e-5) if suffix else (1e-3, 2e-3)
        if rel_l2 > limits[0] or max_peak > limits[1]:
            raise ValueError("numerical comparison failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="command", required=True)
    for name in ("extract", "synthetic"):
        sub = subs.add_parser(name)
        sub.add_argument("dst", type=Path)
        sub.add_argument("--seed", type=int, default=41)
        if name == "extract":
            sub.add_argument("--pack", type=Path, required=True)
            sub.add_argument("--model", type=Path, required=True)
            sub.add_argument("--layer", type=int, required=True)
            sub.add_argument("--expert", type=int, required=True)
        else:
            sub.add_argument("--gate", choices=TYPES, required=True)
            sub.add_argument("--down", choices=TYPES, required=True)
    sub = subs.add_parser("compare")
    sub.add_argument("reference", type=Path)
    sub.add_argument("result", type=Path)
    args = cli.parse_args()
    {"extract": extract, "synthetic": synthetic, "compare": compare}[args.command](args)

