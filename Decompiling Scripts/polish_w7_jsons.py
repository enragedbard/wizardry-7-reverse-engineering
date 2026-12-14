import json
import struct
from pathlib import Path

b = Path("gamedata/SCENARIO.DBS").read_bytes()
out_dir = Path("extracted_data")

# 1. Polish items.json (exact uint16 gold value at +22, clean display_name)
items = json.loads((out_dir / "items.json").read_text())
for it in items:
    off = 0x000380 + it["id"] * 0x48
    it["display_name"] = it["name"].replace("/", " ").strip()
    it["gold_value"] = struct.unpack_from("<H", b, off + 22)[0]
(out_dir / "items.json").write_text(json.dumps(items, indent=2))

# 2. Polish monsters.json (250 true monsters 0..249, exact MONxx sprite_id at off + 0xE5)
monsters = json.loads((out_dir / "monsters.json").read_text())[:250]
for m in monsters:
    off = 0x037040 + m["id"] * 0xE8
    # Check byte at off + 0xE5 (or off + 0xE6 when off + 0xE5 == 0xFF)
    b_e5, b_e6 = b[off + 0xE5], b[off + 0xE6]
    pic_idx = b_e6 if b_e5 == 0xFF else b_e5
    m["sprite_id"] = f"MON{pic_idx:02d}" if pic_idx < 85 else None
(out_dir / "monsters.json").write_text(json.dumps(monsters, indent=2))

samples = [(m["name"], m["sprite_id"]) for m in monsters if m["name"] in ("RAVEN", "CAVE SLIME", "T'RANG YOUNGER", "UMPANI RUFFIAN", "GORN SPEARMAN", "RATTKIN ROGUE", "BATTLE DROID", "HORRAGOTH")]
print(f"Polished {len(items)} items and {len(monsters)} monsters!")
print("Verified Sprite Mappings:", samples)