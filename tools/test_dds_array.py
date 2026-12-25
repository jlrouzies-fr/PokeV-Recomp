import struct
import tempfile
from pathlib import Path
import unittest

from za.dds_array import assemble


class ArrayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / 'out.dds'

    def slice(self, key, fmt=98, size=48):
        header = bytearray(148)
        struct.pack_into('<4sI', header, 0, b'DDS ', 124)
        struct.pack_into('<II8xI', header, 12, 4, 4, 3)
        struct.pack_into('<4s', header, 84, b'DX10')
        struct.pack_into('<4I', header, 128, fmt, 3, 0, 1)
        p = self.root / str(key)
        p.write_bytes(header + bytes([key]) * size)
        return p

    def test_order_and_no_overwrite(self):
        paths = [self.slice(7), self.slice(2)]
        assemble(paths, self.dest)
        data = self.dest.read_bytes()
        self.assertEqual(struct.unpack_from('<I', data, 140)[0], 2)
        self.assertEqual(data[148:], bytes([7])*48 + bytes([2])*48)
        with self.assertRaises(FileExistsError):
            assemble(paths[::-1], self.dest)
        self.assertEqual(self.dest.read_bytes(), data)

    def test_bad_input_leaves_no_output(self):
        for bad in [self.slice(2, 99), self.slice(3, size=47), self.slice(4, 28)]:
            with self.assertRaises(ValueError):
                assemble([self.slice(1), bad], self.dest)
            self.assertFalse(self.dest.exists())


if __name__ == '__main__':
    unittest.main()
