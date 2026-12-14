"""Write the aligned second half of each DS4 expert to a sparse file on a second SSD."""
import argparse
import hashlib
import mmap
import os
from pathlib import Path
import tempfile

PAGE = 4096
HEADER = 65536
MAGIC = b"MAYA-DS4-EXPERTS 1\n"
TAIL_MAGIC = b"MAYA-DS4-TAILS 1\n"


def describe(fd):
    header = os.pread(fd, HEADER, 0).rstrip(b'\0')
    if not header.startswith(MAGIC) or not header.endswith(b'END\n'):
        raise ValueError('unsupported main sidecar')
    base = HEADER
    tails = []
    for line in header.splitlines():
        if line.startswith(b'L '):
            layer, count, *parts = map(int, line.split()[1:])
            if len(parts) != 12 or count < 1 or min(parts[3::4]) < 1:
                raise ValueError(f'invalid layer {layer}')
            size = sum((n + PAGE - 1) // PAGE * PAGE for n in parts[3::4])
            split = size // (2 * PAGE) * PAGE
            tails.extend((base + i * size + split, size - split) for i in range(count))
            base += count * size
    if not tails or os.fstat(fd).st_size != base:
        raise ValueError('main sidecar size does not match the index')
    return (TAIL_MAGIC + header[len(MAGIC):]).ljust(HEADER, b'\0'), tails, base


def build(source, output):
    if output.exists():
        raise FileExistsError(output)
    with source.open('rb', buffering=0) as metadata:
        header, tails, length = describe(metadata.fileno())
        source_stat = os.fstat(metadata.fileno())
        # Open the same inode for direct I/O even if the source path changes.
        reader = os.open(f'/proc/self/fd/{metadata.fileno()}', os.O_RDONLY | os.O_DIRECT)
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix='.maya-tail-') as tmp:
                tmp.write(header)
                tmp.flush()
                os.ftruncate(tmp.fileno(), length)
                writer = os.open(f'/proc/self/fd/{tmp.fileno()}', os.O_RDWR | os.O_DIRECT)
                try:
                    expected = hashlib.sha256(header)
                    actual = hashlib.sha256(os.pread(tmp.fileno(), HEADER, 0))
                    with mmap.mmap(-1, max(n for _, n in tails)) as buf:
                        for verify in (False, True):
                            for off, n in tails:
                                with memoryview(buf)[:n] as part:
                                    if os.preadv(writer if verify else reader, [part], off) != n:
                                        raise OSError('incomplete direct read')
                                    if verify:
                                        actual.update(part)
                                    else:
                                        expected.update(part)
                                        if os.pwritev(writer, [part], off) != n:
                                            raise OSError('incomplete direct write')
                            if not verify:
                                os.fdatasync(writer)
                    if actual.digest() != expected.digest() or os.fstat(metadata.fileno()).st_mtime_ns != source_stat.st_mtime_ns:
                        raise ValueError('sidecar readback or source validation failed')
                    os.fchmod(writer, 0o444)
                    os.fsync(writer)
                    os.link(tmp.name, output)
                    parent = os.open(output.parent, os.O_DIRECTORY)
                    try:
                        os.fsync(parent)
                    finally:
                        os.close(parent)
                    print(f'verified {len(tails)} tails, {sum(n for _, n in tails)} payload bytes, SHA256 {actual.hexdigest()}')
                finally:
                    os.close(writer)
        finally:
            os.close(reader)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
