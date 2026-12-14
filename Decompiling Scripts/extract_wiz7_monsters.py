#!/usr/bin/env python3
"""extract_wiz7_monsters.py -- Wizardry 7 gamedata/MON00..MON84.PIC -> PNG.

This is the EXACT logic of bane/data/pic_decoder.py (Wizardry 6 .PIC decoder),
ported standalone, with these deltas for Wizardry 7 256-color VGA:

  - Palette: gamedata/PALETTE.DEF, 768 bytes = 256 RGB triples, each channel
    is 0..63 and is scaled by 4 to 0..255.
  - Tile size: an 8x8 tile is 8 planes x 8 bytes = 64 bytes (VGA 8bpp),
    replacing the EGA 4 planes x 8 bytes = 32 bytes in pic_decoder.py.
  - Absent tiles are pre-filled with 0xFF across every plane, which in 8-plane
    form decodes to palette index 255 -> emitted as a transparent PNG pixel.

Frame-table modes:

  records (default, faithful to pic_decoder.py):
    header_size = LE16 at decompressed[0:2]
    consecutive 24-byte records from decompressed[0], each:
        word0 = LE16 pixel offset (absolute)
        word1 = low byte = width_tiles, high byte = height_tiles
        20 mask bytes (row-major, bit0 of byte0 = tile 0)
    payload length = popcount(mask) * tile_bytes, sparse tiles taken from the
    payload in row-major bit order.

  seg16 (Wizardry 7 scheme, NOT present in pic_decoder.py):
    4-byte header entries b0..b3; pixel offset = (b0 * 16 + b2), taken
    RELATIVE to the data start at header_size. Dimensions come from
    --tile-w / --tile-h (the pasted code defines no Wiz7 dims); mask = all
    tiles set; entry b0==0 and b2==0 is the empty-frame sentinel.

Usage:
    python extract_wiz7_monsters.py                       # gamedata/ in cwd
    python extract_wiz7_monsters.py --gamedata DIR --out MON_vga_sprites
    python extract_wiz7_monsters.py --frame-mode seg16 --tile-w 6 --tile-h 8

Requires only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

# ---- constants mirroring pic_decoder.py ----
PIC_FRAME_RECORD_SIZE = 24
TILE = 8
EGA_TILE_BYTES = 32
VGA_TILE_BYTES = 64
CHUNK = 0x1000


def decode_rle(data: bytes) -> bytes:
    """Exact port of pic_decoder._decode_rle.

    Reads the compressed stream in 0x1000-byte chunks, processing control
    bytes at indices 0..0x0FFE per chunk. 0x00 terminates the stream.
    0x01..0x7F: next N bytes literal. 0x80..0xFF: next byte repeated 256-N.
    """
    out = bytearray()
    done = False
    offset = 0

    while not done and offset < len(data):
        chunk = data[offset:offset + CHUNK]
        offset += CHUNK
        i = 0
        while i < 0x0FFF:
            if i >= len(chunk):
                break
            ctrl = chunk[i]
            i += 1
            if ctrl == 0x00:
                done = True
                break
            elif (ctrl & 0x80) == 0x00:
                for _ in range(ctrl):
                    if i < len(chunk):
                        out.append(chunk[i])
                        i += 1
            else:
                if i < len(chunk):
                    value = chunk[i]
                    i += 1
                    out.extend([value] * (256 - ctrl))

    return bytes(out)


def iter_frame_entries(decompressed: bytes, header_size: int, tile_bytes: int):
    """Exact port of pic_decoder._iter_frame_entries (24-byte records)."""
    entries = []
    record_count = header_size // PIC_FRAME_RECORD_SIZE

    for idx in range(record_count):
        start = idx * PIC_FRAME_RECORD_SIZE
        end = start + PIC_FRAME_RECORD_SIZE
        if end > len(decompressed):
            break

        record_data = decompressed[start:end]
        words = struct.unpack("<2H", record_data[:4])
        offset = words[0]
        wh = words[1]
        mask_bytes = record_data[4:]

        if offset == 0 and wh == 0:
            continue

        width_tiles = wh & 0xFF
        height_tiles = (wh >> 8) & 0xFF

        if width_tiles == 0 or height_tiles == 0:
            continue

        entries.append((offset, width_tiles, height_tiles, mask_bytes))

    return entries


def iter_seg16_entries(decompressed: bytes, header_size: int, tile_w: int, tile_h: int):
    """Wizardry 7 4-byte frame entries: offset = seg * 16 + b2.

    NOT part of pic_decoder.py. Entries live in the header region
    (decompressed[2:header_size]); the pixel offset is relative to the data
    start at header_size. Dimensions come from the caller because the pasted
    code defines no Wiz7 dims per entry.
    """
    entries = []
    full_mask = bytes([0xFF] * ((tile_w * tile_h + 7) // 8))
    pos = 2
    while pos + 4 <= header_size:
        b0, b1, b2, b3 = decompressed[pos:pos + 4]
        pos += 4
        if b0 == 0 and b2 == 0:
            continue  # empty frame sentinel
        entries.append((header_size + b0 * 16 + b2, tile_w, tile_h, full_mask))
    return entries


def decode_frame(offset: int, width_tiles: int, height_tiles: int,
                 mask_bytes: bytes, decompressed: bytes,
                 tile_bytes: int, msb_first: bool):
    """Exact sparse->dense tile reconstruction of pic_decoder.decode_pic_frames,
    generalized to tile_bytes per tile (32 EGA / 64 VGA), then planar->pixels."""
    width = width_tiles * TILE
    height = height_tiles * TILE

    set_bits = 0
    for b in mask_bytes:
        set_bits += b.bit_count()

    byte_len = set_bits * tile_bytes
    if offset + byte_len > len(decompressed):
        return None

    payload = decompressed[offset:offset + byte_len]

    # Absent tiles: 0xFF in every plane byte -> all color bits set -> index 255.
    full_data = bytearray(b'\xff' * (width_tiles * height_tiles * tile_bytes))
    payload_ptr = 0
    total_tiles = width_tiles * height_tiles

    for tile_idx in range(total_tiles):
        byte_pos = tile_idx // 8
        bit_pos = tile_idx % 8
        is_set = False
        if byte_pos < len(mask_bytes):
            if mask_bytes[byte_pos] & (1 << bit_pos):
                is_set = True
        if is_set:
            if payload_ptr + tile_bytes <= len(payload):
                full_data[tile_idx * tile_bytes:(tile_idx + 1) * tile_bytes] = \
                    payload[payload_ptr:payload_ptr + tile_bytes]
                payload_ptr += tile_bytes

    # Tiled planar -> indexed pixels. tile_bytes // 8 planes, plane p supplies
    # color bit p, plane byte row r covers tile row r, bit order per msb_first.
    planes = tile_bytes // TILE
    pixels = [255] * (width * height)
    for tile_idx in range(total_tiles):
        tr = tile_idx // width_tiles
        tc = tile_idx % width_tiles
        base = tile_idx * tile_bytes
        for row in range(TILE):
            y = tr * TILE + row
            for col in range(TILE):
                x = tc * TILE + col
                bit_in = 7 - col if msb_first else col
                idx = 0
                for pl in range(planes):
                    b = full_data[base + pl * TILE + row]
                    if b & (1 << bit_in):
                        idx |= 1 << pl
                pixels[y * width + x] = idx
    return width, height, pixels


def load_palette(path: Path):
    """PALETTE.DEF: 768 bytes, 256 RGB triples, channels 0..63 scaled by 4."""
    raw = path.read_bytes()
    if len(raw) < 768:
        raise SystemExit(f"{path}: expected 768 bytes, got {len(raw)}")
    return [(raw[i] * 4, raw[i + 1] * 4, raw[i + 2] * 4) for i in range(0, 768, 3)]


def write_png(path: Path, width: int, height: int, pixels: list[int],
             palette: list[tuple[int, int, int]], transparent_index: int):
    """Minimal pure-stdlib RGBA PNG writer."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            i = pixels[y * width + x]
            r, g, b = palette[i]
            a = 0 if i == transparent_index else 255
            raw += bytes((r, g, b, a))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def main():
    ap = argparse.ArgumentParser(
        description="Decode Wizardry 7 MON00..MON84.PIC frames to PNG using "
                    "the pic_decoder.py logic adapted for VGA + PALETTE.DEF.")
    ap.add_argument("--gamedata", default="gamedata", help="directory containing MON*.PIC and PALETTE.DEF")
    ap.add_argument("--palette", default=None, help="path to PALETTE.DEF (default: <gamedata>/PALETTE.DEF)")
    ap.add_argument("--out", default="MON_vga_sprites", help="output directory")
    ap.add_argument("--header-skip", type=int, default=None, help="override header_size")
    ap.add_argument("--lsb-first", action="store_true", help="LSB-first plane bit order (pic_decoder uses msb_first=True)")
    ap.add_argument("--transparent-index", type=int, default=255,
                    help="palette index treated as transparent in PNG (0xFF-fill decodes to 255 in 8-plane)")
    ap.add_argument("--tile-bytes", type=int, default=VGA_TILE_BYTES, help="bytes per tile: 64 VGA, 32 EGA")
    ap.add_argument("--frame-mode", choices=["records", "seg16"], default="records",
                    help="records = exact pic_decoder 24-byte table; seg16 = Wiz7 seg*16+b2 (experimental)")
    ap.add_argument("--tile-w", type=int, default=6, help="seg16 mode: tile width in tiles (pixels = w*8)")
    ap.add_argument("--tile-h", type=int, default=8, help="seg16 mode: tile height in tiles")
    args = ap.parse_args()

    gamedata = Path(args.gamedata)
    pal_path = Path(args.palette) if args.palette else gamedata / "PALETTE.DEF"
    if not pal_path.exists():
        raise SystemExit(f"palette file not found: {pal_path}")
    palette = load_palette(pal_path)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    msb_first = not args.lsb_first
    total = 0

    for n in range(85):
        f = gamedata / f"MON{n:02d}.PIC"
        if not f.exists():
            continue
        data = f.read_bytes()
        dec = decode_rle(data)
        if len(dec) < 2:
            print(f"{f.name}: decompressed too short ({len(dec)} bytes)")
            continue
        header_size = args.header_skip if args.header_skip is not None \
            else struct.unpack("<H", dec[:2])[0]
        if header_size > len(dec):
            print(f"{f.name}: header_size {header_size} > decompressed {len(dec)} bytes; skipping")
            continue

        if args.frame_mode == "records":
            entries = iter_frame_entries(dec, header_size, args.tile_bytes)
        else:
            entries = iter_seg16_entries(dec, header_size, args.tile_w, args.tile_h)

        made = 0
        for k, (offset, wt, ht, mask) in enumerate(entries):
            result = decode_frame(offset, wt, ht, mask, dec, args.tile_bytes, msb_first)
            if result is None:
                continue
            w, h, pixels = result
            png_path = outdir / f"MON{n:02d}_frame{k:02d}_{w}x{h}.png"
            write_png(png_path, w, h, pixels, palette, args.transparent_index)
            made += 1

        print(f"{f.name}: file {len(data)}, decompressed {len(dec)}, header_size {header_size}, "
              f"{len(entries)} frame entries, {made} PNGs")
        total += made

    print(f"done: {total} PNGs written to {outdir}")


if __name__ == "__main__":
    main()
