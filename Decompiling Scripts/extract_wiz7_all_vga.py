from pathlib import Path
from PIL import Image

gamedata = Path("gamedata")
pal_raw = (gamedata / "PALETTE.DEF").read_bytes()
palette = []
for i in range(0, 768, 3):
    palette.extend([
        min(255, pal_raw[i] * 4),
        min(255, pal_raw[i + 1] * 4),
        min(255, pal_raw[i + 2] * 4),
    ])

# 1. Export all 10 full-screen 320x200 VGA screens (64,000 bytes each)
screens_dir = Path("extracted_data/vga_screens")
screens_dir.mkdir(parents=True, exist_ok=True)
for vga in sorted(gamedata.glob("*.VGA")):
    data = vga.read_bytes()
    if len(data) == 64000:
        img = Image.frombytes("P", (320, 200), data)
        img.putpalette(palette)
        img.save(screens_dir / f"{vga.stem}.png")

# 2. Export all 33 character portraits (26x30 = 780 bytes each -> 25,740 bytes)
port_dir = Path("extracted_data/portraits")
port_dir.mkdir(parents=True, exist_ok=True)
for old in port_dir.glob("portrait_*.png"):
    old.unlink()

pdata = (gamedata / "PORTDATA.VGA").read_bytes()
w, h = 26, 30
tile_bytes = w * h
count = len(pdata) // tile_bytes

sheet = Image.new("P", (11 * w, 3 * h))
sheet.putpalette(palette)
for idx in range(count):
    chunk = pdata[idx * tile_bytes : (idx + 1) * tile_bytes]
    img = Image.frombytes("P", (w, h), chunk)
    img.putpalette(palette)
    img.save(port_dir / f"portrait_{idx:02d}.png")
    sheet.paste(img, ((idx % 11) * w, (idx // 11) * h))

sheet.save(port_dir / "_portraits_sheet.png")
print(f"Exported {count} portraits ({w}x{h}) + contact sheet -> {port_dir}")