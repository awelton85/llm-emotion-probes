"""Split a .npy file along its first axis into N parts (standard library only).
usage: python split_npy.py out\\test_v2_mean.npy 2   ->  out\\test_v2_mean.part0of2.npy, ...part1of2.npy
"""
import ast, struct, sys

path, n = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as f:
    assert f.read(6) == b"\x93NUMPY"
    major, minor = f.read(2)
    hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
    header = ast.literal_eval(f.read(hlen).decode("latin1"))
    shape, descr = header["shape"], header["descr"]
    itemsize = int(descr[2:])
    row = itemsize
    for d in shape[1:]:
        row *= d
    per = -(-shape[0] // n)
    for k in range(n):
        rows = min(per, shape[0] - k * per)
        if rows <= 0:
            break
        dct = "{'descr': '%s', 'fortran_order': False, 'shape': (%s), }" % (descr, ", ".join(str(x) for x in (rows,) + tuple(shape[1:])))
        pad = (64 - (10 + len(dct) + 1) % 64) % 64
        hdr = (dct + " " * pad + "\n").encode("latin1")
        out = path[:-4] + f".part{k}of{n}.npy"
        with open(out, "wb") as g:
            g.write(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr)
            left = rows * row
            while left:
                chunk = f.read(min(left, 1 << 24))
                g.write(chunk)
                left -= len(chunk)
        print(out, rows, "rows")
