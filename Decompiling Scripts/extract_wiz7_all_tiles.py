import struct
from pathlib import Path
from PIL import Image

gd = Path("gamedata")
pal_raw = (gd / "PALETTE.DEF").read_bytes()
palette = []
for i in range(0, 768, 3):
    palette.extend([
        min(255, pal_raw[i] * 4),
        min(255, pal_raw[i + 1] * 4),
        min(255, pal_raw[i + 2] * 4),
    ])

files = [
    "BASEDATA.VGA", "CAVEDATA.VGA", "MAZEDATA.VGA",
    "OCAVDATA.VGA", "OTWNDATA.VGA", "TILEDATA.VGA",
    "TOWNDATA.VGA", "TREEDATA.VGA", "WATRDATA.VGA"
]

out_root = Path("extracted_data/tiles")
out_root.mkdir(parents=True, exist_ok=True)

for fname in files:
    b = (gd / fname).read_bytes()
    cnt, _ = struct.unpack_from("<HH", b, 0)
    descs = []
    for i in range(cnt):
        _, _, w_units, h = struct.unpack_from("<HHBB", b, 4 + i * 6)
        descs.append((w_units * 8, h))

    total_px_bytes = sum(w * h for w, h in descs)
    pix_start = len(b) - total_px_bytes

    sub_dir = out_root / fname.replace(".VGA", "")
    sub_dir.mkdir(parents=True, exist_ok=True)
    for old in sub_dir.glob("*.png"):
        old.unlink()

    cur = pix_start
    tiles = []
    for idx, (w, h) in enumerate(descs):
        sz = w * h
        if w > 0 and h > 0:
            chunk = b[cur : cur + sz]
            px = bytes(0 if v == 0xFF else v for v in chunk)
            img = Image.frombytes("P", (w, h), px)
            img.putpalette(palette)
            img.save(sub_dir / f"tile_{idx:03d}_{w}x{h}.png")
            tiles.append((w, h, img))
        cur += sz

    if tiles:
        cols = 8
        rows = (len(tiles) + cols - 1) // cols
        cell_w = max(t[0] for t in tiles) + 4
        cell_h = max(t[1] for t in tiles) + 4
        sheet = Image.new("P", (cols * cell_w, rows * cell_h), 0)
        sheet.putpalette(palette)
        for idx, (w, h, img) in enumerate(tiles):
            sheet.paste(img, ((idx % cols) * cell_w, (idx // cols) * cell_h))
        sheet.save(sub_dir / "_sheet.png")

    print(f"{fname:14s}: pix_start=0x{pix_start:04X} ({pix_start}), exported={len(tiles):3d} tiles -> {sub_dir}")