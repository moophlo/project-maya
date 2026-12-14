"""Build and verify a Linux host-local sidecar for Maya's DS4 GGUF RAM store.

Usage: python3 tools/ds4/expert_sidecar.py PACK MODEL_DIR OUTPUT
The reader checks source file identities and the pack's tensor geometry at startup.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import tempfile
from contextlib import ExitStack

PAGE = 4096
HEADER = 65536
WEIGHT = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight")


def aligned(n):
    return (n + PAGE - 1) // PAGE * PAGE


def geometry(pack):
    settings = dict(line.split(maxsplit=1) for line in (pack / "ds4.txt").read_text().splitlines() if line.strip())
    layers, experts = (int(settings[key]) for key in ("num_hidden_layers", "n_routed_experts"))
    names, tensors = {}, {}
    for line in (pack / "tensors.txt").read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["file"]:
            names[int(fields[1])] = line.split(maxsplit=2)[2]
        if fields[:1] != ["t"] or not (match := WEIGHT.fullmatch(fields[1])):
            continue
        key = tuple(map(int, match.groups()))
        if key in tensors:
            raise ValueError(f"duplicate tensor {key}")
        tensors[key] = tuple(map(int, fields[3:6]))
    if experts < 1 or layers < 1:
        raise ValueError("empty expert geometry")
    rows = []
    for layer in range(layers):
        parts = []
        for role in (1, 3, 2):
            file, offset, size = tensors[layer, 0, role]
            stride = tensors[layer, 1, role][1] - offset if experts > 1 else size
            if size < 1 or stride < size or offset < 0:
                raise ValueError(f"invalid dimensions at layer {layer}")
            for expert in range(experts):
                if tensors[layer, expert, role] != (file, offset + stride * expert, size):
                    raise ValueError(f"irregular tensor at {(layer, expert, role)}")
            parts.append((file, offset, stride, size))
        rows.append(parts)
    return rows, experts, names


def describe(rows, count, sources):
    lines = ["MAYA-DS4-EXPERTS 1"]
    for index, source in sorted(sources.items()):
        s = os.fstat(source.fileno())
        lines.append(f"F {index} {s.st_dev} {s.st_ino} {s.st_size} {s.st_mtime_ns}")
    length = HEADER
    for layer, parts in enumerate(rows):
        for file, start, stride, size in parts:
            if start + stride * (count - 1) + size > os.fstat(sources[file].fileno()).st_size:
                raise ValueError(f"tensor exceeds source size at layer {layer}")
        fields = " ".join(str(x) for part in parts for x in part)
        lines.append(f"L {layer} {count} {fields}")
        length += count * sum(aligned(p[3]) for p in parts)
    data = ("\n".join(lines) + "\nEND\n").encode("ascii")
    if len(data) > HEADER:
        raise ValueError("expert index exceeds header")
    return data.ljust(HEADER, b"\0"), length


def build(pack, model, output):
    if output.exists():
        raise FileExistsError(output)
    rows, experts, names = geometry(pack)
    with ExitStack() as stack:
        used = sorted({part[0] for row in rows for part in row})
        sources = {i: stack.enter_context((model / names[i]).open("rb", buffering=0)) for i in used}
        for source in sources.values():
            os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
        header, length = describe(rows, experts, sources)
        stream = stack.enter_context(tempfile.NamedTemporaryFile(dir=output.parent, prefix=".maya-sidecar-"))
        os.posix_fallocate(stream.fileno(), 0, length)
        stream.write(header)
        expected = hashlib.sha256(header)
        for layer, parts in enumerate(rows):
            for expert in range(experts):
                for i, start, stride, size in parts:
                    buf = os.pread(sources[i].fileno(), size, start + expert * stride)
                    if len(buf) != size:
                        raise IOError("short source read")
                    padding = bytes(aligned(size) - size)
                    stream.write(buf)
                    stream.write(padding)
                    expected.update(buf)
                    expected.update(padding)
            stream.flush()
            os.fdatasync(stream.fileno())
            os.posix_fadvise(stream.fileno(), 0, stream.tell(), os.POSIX_FADV_DONTNEED)
            print(f"layer {layer + 1}/{len(rows)}", flush=True)
        if stream.tell() != length or describe(rows, experts, sources)[0] != header:
            raise IOError("source or layout changed during build")
        stream.seek(0)
        actual = hashlib.sha256()
        while chunk := stream.read(8 << 20):
            actual.update(chunk)
        if actual.digest() != expected.digest():
            raise IOError("sidecar readback differs from source stream")
        os.fchmod(stream.fileno(), 0o444)
        os.fsync(stream.fileno())
        os.link(stream.name, output)  # Atomic publication; never overwrite another builder.
        parent = os.open(output.parent, os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
        print(f"verified {len(rows)*experts} experts, {length} bytes, SHA256 {actual.hexdigest()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "model", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.pack, args.model, args.output)
