"""Combine individual BC-compressed DX10 DDS slices in explicit layer order."""
import argparse
from pathlib import Path
import struct
import tempfile


def read_slice(path):
    with path.open('rb') as f:
        header = f.read(148)
        if (len(header) != 148 or header[:4] != b'DDS ' or header[84:88] != b'DX10'
                or struct.unpack_from('<I', header, 4)[0] != 124):
            raise ValueError(f'{path}: expected a DX10 DDS file')
        fmt, dim, flags, count = struct.unpack_from('<4I', header, 128)
        h, w, levels = struct.unpack_from('<II8xI', header, 12)
        levels = levels or 1
        if dim != 3 or flags & 4 or count != 1 or fmt not in (71, 72, 77, 78, 98, 99):
            raise ValueError(f'{path}: expected a single BC1, BC3 or BC7 texture')
        if not (0 < w <= 16384 and 0 < h <= 16384 and levels <= max(w, h).bit_length()):
            raise ValueError(f'{path}: invalid dimensions or mip count')
        block = 8 if fmt in (71, 72) else 16
        size = sum(((max(1, w >> i) + 3) // 4) * ((max(1, h >> i) + 3) // 4) * block
                   for i in range(levels))
        if path.stat().st_size != size + 148 or size > 128 << 20:
            raise ValueError(f'{path}: invalid payload size')
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f'{path}: incomplete read')
        return (w, h, levels, fmt), header, data


def assemble(paths, dest):
    if not 2 <= len(paths) <= 2048:
        raise ValueError('expected 2 to 2048 ordered slices')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / 'array.dds'
        with staged.open('wb') as f:
            for index, path in enumerate(paths):
                layout, header, data = read_slice(path)
                if index == 0:
                    if len(data) * len(paths) > 256 << 20:
                        raise ValueError('exceeds the 256 MiB array upload limit')
                    expected = layout
                    hdr = bytearray(header)
                    struct.pack_into('<I', hdr, 140, len(paths))
                    f.write(hdr)
                elif layout != expected:
                    raise ValueError(f'{path}: {layout} differs from first slice {expected}')
                f.write(data)
        # Publish only a complete file, without overwriting an existing pack.
        dest.hardlink_to(staged)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('slices', type=Path, nargs='+', help='one DX10 DDS per layer in index order')
    args = parser.parse_args()
    assemble(args.slices, args.output)
