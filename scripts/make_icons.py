"""Build the app icons from the hand drawing (run on a Mac; the results are kept in assets/).

    python3 scripts/make_icons.py

Uses only macOS tools (sips, iconutil) and plain Python, so nothing needs installing.
Writes assets/lslm.png (1024 px, for Linux), assets/lslm.icns (macOS) and assets/lslm.ico (Windows).
"""
import os
import shutil
import struct
import subprocess
import tempfile
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
DRAWING = os.path.join(ASSETS, "icon-drawing.jpg")
CROP = (0, 0, 1345)  # x, y, side of the square to use (the drawing is already cropped to 1345 px)
CANVAS, SHAPE = 1024, 824  # the macOS icon grid: an 824 px rounded square on a 1024 px canvas


def sips(*args):
    subprocess.run(["sips", *args], check=True, capture_output=True)


def read_bmp24(path):
    d = open(path, "rb").read()
    off = struct.unpack("<I", d[10:14])[0]
    w, h = struct.unpack("<ii", d[18:26])
    assert struct.unpack("<H", d[28:30])[0] == 24, "expected a 24-bit BMP from sips"
    row = (w * 3 + 3) & ~3
    rows = [d[off + i * row: off + i * row + w * 3] for i in range(abs(h))]
    return w, abs(h), rows if h < 0 else rows[::-1]  # top-down


def inside(x, y):
    """Superellipse |x|^5 + |y|^5 <= 1, close to Apple's rounded square."""
    r = SHAPE / 2
    return (abs(x - CANVAS / 2) / r) ** 5 + (abs(y - CANVAS / 2) / r) ** 5 <= 1


def coverage(px, py):
    corners = [inside(px + dx, py + dy) for dx in (0, 1) for dy in (0, 1)]
    if all(corners):
        return 255
    if not any(corners):
        return 0
    n = 4  # edge pixel: sample a 4x4 grid
    hits = sum(inside(px + (i + .5) / n, py + (j + .5) / n) for i in range(n) for j in range(n))
    return round(255 * hits / (n * n))


def write_png(path, w, h, rgba_rows):
    raw = b"".join(b"\x00" + r for r in rgba_rows)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def write_ico(path, pngs):
    """An .ico whose images are stored as PNG (supported since Windows Vista)."""
    head = struct.pack("<HHH", 0, 1, len(pngs))
    offset, entries, blobs = 6 + 16 * len(pngs), b"", b""
    for size, data in pngs:
        s = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", s, s, 0, 0, 1, 32, len(data), offset)
        blobs += data
        offset += len(data)
    open(path, "wb").write(head + entries + blobs)


def main():
    tmp = tempfile.mkdtemp()
    try:
        x, y, side = CROP
        sips("-c", str(side), str(side), "--cropOffset", str(y), str(x), DRAWING, "--out", f"{tmp}/crop.jpg")
        sips("-z", str(SHAPE), str(SHAPE), f"{tmp}/crop.jpg", "--out", f"{tmp}/crop.jpg")
        sips("-s", "format", "bmp", f"{tmp}/crop.jpg", "--out", f"{tmp}/crop.bmp")
        w, h, rows = read_bmp24(f"{tmp}/crop.bmp")
        pad = (CANVAS - SHAPE) // 2
        out = []
        for py in range(CANVAS):
            line = bytearray(CANVAS * 4)
            for px in range(CANVAS):
                a = coverage(px, py)
                if a:
                    sx, sy = min(max(px - pad, 0), w - 1), min(max(py - pad, 0), h - 1)
                    b, g, r = rows[sy][sx * 3: sx * 3 + 3]
                    line[px * 4: px * 4 + 4] = bytes((r, g, b, a))
            out.append(bytes(line))
        png = os.path.join(ASSETS, "lslm.png")
        write_png(png, CANVAS, CANVAS, out)

        iconset = f"{tmp}/lslm.iconset"
        os.makedirs(iconset)
        for s in (16, 32, 128, 256, 512):
            sips("-z", str(s), str(s), png, "--out", f"{iconset}/icon_{s}x{s}.png")
            sips("-z", str(2 * s), str(2 * s), png, "--out", f"{iconset}/icon_{s}x{s}@2x.png")
        subprocess.run(["iconutil", "-c", "icns", iconset, "-o", os.path.join(ASSETS, "lslm.icns")], check=True)

        pngs = []
        for s in (16, 24, 32, 48, 64, 128, 256):
            sips("-z", str(s), str(s), png, "--out", f"{tmp}/ico{s}.png")
            pngs.append((s, open(f"{tmp}/ico{s}.png", "rb").read()))
        write_ico(os.path.join(ASSETS, "lslm.ico"), pngs)
        print("written assets/lslm.png, assets/lslm.icns, assets/lslm.ico")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
