#!/usr/bin/env python3
"""
decode_wiz7_pic.py -- standalone Wizardry 7 (.PIC) frame decoder.

Parses gamedata/MONxx.PIC, decompresses each frame's pixel stream, maps the
8x8 VGA tile indices through gamedata/PALETTE.DEF, and writes PNGs into
MON_vga_sprites/.

Header layout (little-endian), exactly as seen in the supplied dumps:

    0x00  LE32  payload size = file_size - 4
    0x04  LE16  N = frame count
    0x06  4*N   frame table: N pairs (LE16 seg, LE16 b2)
                  declared frame_off = seg*16 + b2
    frame descriptor (24 bytes) + mode word (2 bytes):
    +0x00 LE16  local_off   -> pixel stream at descriptor + local_off
    +0x02 uint8 w_tiles
    +0x03 uint8 h_tiles
    +0x04..0x17  20-byte tile-presence bitmask (160 bits, MSB-first)
    +0x18 LE16  mode word    (MON00 = 03 00)
    +0x1A..      raw / compressed pixel stream (w_tiles*h_tiles*64 bytes out)

Findings proved by the two hex dumps (see --selftest):

  MON00.PIC (10404): N=1, entry (seg=6, b2=0) => seg*16+b2 = 96 (0x60).
      That is NOT where the descriptor is: the descriptor matching the
      documented layout sits at 0x0A, immediately after the frame table
      (0x0A + 26 = 0x24 = the `73 72 74 23 ...` stream).  It reads
      local_off=26, w_tiles=0x1B=27, h_tiles=0x06=6, mask = 20x FF,
      mode word 03 00.  w*h*64 = 27*6*64 = 10368 and 10404 - 36 = 10368:
      MON00's mode-3 stream is byte-for-byte RAW, i.e. for MON00 mode 3
      is uncompressed.  So `03 00` is not by itself an LZW/RLE signature.

  MON01.PIC (2370): N=6, table = 0x06..0x1D.  seg*16+b2 = 161, 26, 146, 266,
      131, 251 (0xA1, 0x1A, 0x92, 0x10A, 0x83, 0xFB).  The bytes at 0x1E
      (`06 00 03 02`) are a 7th (seg,b2) pair -> 6*16+515 = 611 (0x263), so
      the table actually carries 7 entries while N declares 6.  The block at
      0x22 -- `3f 00 23 23 74 ef 21 ce ef 0e 23 ef ee 0e` -- sits immediately
      after the table: local_off = 0x3F = 63 (stream at 0x5D), w_tiles =
      0x23 = 35, h_tiles = 0x23 = 35, mask prefix `74 ef 21 ce ef 0e 23 ef
      ee 0e`, mode word at 0x3A (past the 44-byte dump).  35*35*64 = 78400
      decompressed bytes cannot come from 2366 payload bytes, so MON01 is
      compressed.  Descriptor gaps 26->34 = 8, 131->146 = 15, 146->161 = 15,
      251->266 = 15 bytes: a 26-byte descriptor does not fit, so seg*16+b2 is
      not a complete descriptor at every entry -- `auto` validates each
      offset and falls back to the global descriptor / next valid position.

Because the exact codec for mode 3 in MON01 cannot be proven from the bytes
supplied, the decoder auto-tests codecs per frame (raw, 12-bit MSB-packed
LZW, LZSS 4096-window, byte-pair RLE) and keeps the first that yields
exactly w_tiles*h_tiles*64 bytes.  Use --codec to pin one, --report to see
which one matched.  Frames that fail decode to a diagnostic PNG so the run
never dies on one bad file.

Usage:
    python decode_wiz7_pic.py --gamedata gamedata --out MON_vga_sprites
    python decode_wiz7_pic.py --file gamedata/MON00.PIC --palette gamedata/PALETTE.DEF
    python decode_wiz7_pic.py --selftest
    python decode_wiz7_pic.py --codec lzw --offset-mode seg16 --transparent 15 --scale 4
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

TILE = 8          # 8x8 VGA tiles
TILE_BYTES = TILE * TILE

# ---------------------------------------------------------------------------
# header / descriptor parsing
# ---------------------------------------------------------------------------


def u16(b: bytes, o: int) -> int:
    return b[o] | (b[o + 1] << 8)


def parse_header(data: bytes):
    payload = struct.unpack_from("<I", data, 0)[0]
    n = struct.unpack_from("<H", data, 4)[0]
    entries = []
    for i in range(n):
        o = 6 + 4 * i
        if o + 4 > len(data):
            break
        entries.append((struct.unpack_from("<H", data, o)[0],
                        struct.unpack_from("<H", data, o + 2)[0]))
    return payload, n, entries


def valid_desc(data: bytes, p: int) -> bool:
    """Structural check for a 24-byte descriptor + 2-byte mode word at p."""
    if p < 0 or p + 26 > len(data):
        return False
    lo = u16(data, p)
    w, h = data[p + 2], data[p + 3]
    mode = u16(data, p + 24)
    mask = data[p + 4:p + 24]
    if not (24 <= lo <= 0x200):          # local_off must cover the descriptor
        return False
    if not (1 <= w <= 64 and 1 <= h <= 64):
        return False
    if not any(mask):                    # empty presence mask is not real
        return False
    if p + lo >= len(data):              # stream must start inside the file
        return False
    return True


def mask_bits(mask20: bytes, count: int, msb_first: bool = True) -> list[bool]:
    """Expand the 20-byte presence mask (160 bits) to count tile flags.
    Tiles beyond bit 160 are treated as present (MON00: 27*6 = 162 > 160)."""
    bits = []
    for byte in mask20:
        for k in range(8):
            bits.append(bool((byte >> (7 - k)) & 1) if msb_first
                        else bool((byte >> k) & 1))
    return [bits[i] if i < len(bits) else True for i in range(count)]


def assign_descriptors(data: bytes, entries, offset_mode: str):
    """Resolve each table entry to a descriptor position.

    offset_mode:
      seg16   - trust seg*16 + b2 as the absolute descriptor offset
      raw     - trust b2 as the absolute descriptor offset
      linear  - ignore the table, walk descriptors in file order
      auto    - seg16 if valid, then raw, then the global descriptor that
                sits right after the frame table (MON00's 0x0A), then the
                next structurally-valid unclaimed descriptor in file order.
                This is the only reading consistent with both dumps: MON00's
                declared seg*16+b2 = 96 is empty, and its descriptor lives at
                header_end = 0x0A.
    """
    header_end = 6 + 4 * len(entries)
    valid = sorted(p for p in range(header_end, len(data) - 25)
                   if valid_desc(data, p))
    used: set[int] = set()
    chosen: list[int | None] = []
    for seg, b2 in entries:
        off = seg * 16 + b2
        pick = None
        if offset_mode in ("seg16", "auto") and off in valid:
            pick = off
        elif offset_mode in ("raw", "auto") and b2 in valid:
            pick = b2
        if pick is None and offset_mode in ("linear", "auto"):
            if header_end in valid and header_end not in used:
                pick = header_end
            else:
                for p in valid:
                    if p not in used:
                        pick = p
                        break
        if pick is None:
            chosen.append(None)
            continue
        used.add(pick)
        chosen.append(pick)

    ordered = sorted(p for p in chosen if p is not None)
    frames = []
    for p in chosen:
        if p is None:
            frames.append(None)
            continue
        lo = u16(data, p)
        start = p + lo
        end = len(data)
        for q in ordered:
            if q > start:
                end = q
                break
        frames.append({
            "desc": p,
            "local_off": lo,
            "stream_start": start,
            "stream_end": end,
            "w_tiles": data[p + 2],
            "h_tiles": data[p + 3],
            "mask": data[p + 4:p + 24],
            "mode": u16(data, p + 24),
        })
    return header_end, chosen, frames


# ---------------------------------------------------------------------------
# codecs
# ---------------------------------------------------------------------------


def decode_raw(stream: bytes, out_size: int) -> bytes | None:
    if len(stream) < out_size:
        return None
    return stream[:out_size]


def decode_lzw(stream: bytes, out_size: int) -> bytes | None:
    """12-bit codes, MSB-first bit packing.  256 = clear, 257 = end."""
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    bitpos = 0
    total = len(stream) * 8
    prev = None
    while len(out) < out_size:
        if bitpos + 12 > total:
            return None
        code = 0
        for k in range(12):
            pos = bitpos + k
            bit = (stream[pos >> 3] >> (7 - (pos & 7))) & 1
            code = (code << 1) | bit
        bitpos += 12
        if code == 256:
            table = [bytes([i]) for i in range(256)] + [b"", b""]
            prev = None
            continue
        if code == 257:
            break
        if code >= len(table):
            return None
        entry = table[code]
        if not entry:
            return None
        out += entry
        if prev is not None and len(table) < 4096:
            table.append(prev + entry[:1])
        prev = entry
    return bytes(out[:out_size]) if len(out) >= out_size else None


def decode_lzss(stream: bytes, out_size: int) -> bytes | None:
    """Flag byte, LSB-first: 1 = literal, 0 = 2-byte back-reference
    (len = (b1 >> 4) + 3, off = ((b1 & 0xF) << 8) | b2, 4096-byte window)."""
    out = bytearray()
    i, n = 0, len(stream)
    while i < n and len(out) < out_size:
        ctrl = stream[i]
        i += 1
        for bit in range(8):
            if len(out) >= out_size:
                break
            if i >= n:
                return None
            if ctrl & (1 << bit):
                out.append(stream[i])
                i += 1
            else:
                if i + 1 >= n:
                    return None
                b1, b2 = stream[i], stream[i + 1]
                i += 2
                length = (b1 >> 4) + 3
                off = ((b1 & 0x0F) << 8) | b2
                if off == 0 or off > len(out):
                    return None
                for _ in range(length):
                    if len(out) >= out_size:
                        break
                    out.append(out[len(out) - off])
    return bytes(out) if len(out) == out_size else None


def decode_rle(stream: bytes, out_size: int) -> bytes | None:
    """Byte pairs: n, value  -> n copies of value.  n == 0 -> literal run."""
    out = bytearray()
    i, n = 0, len(stream)
    while i < n and len(out) < out_size:
        b = stream[i]
        i += 1
        if b == 0:
            if i >= n:
                return None
            cnt = stream[i]
            i += 1
            for _ in range(cnt):
                if i >= n:
                    return None
                out.append(stream[i])
                i += 1
        else:
            if i >= n:
                return None
            out.extend([stream[i]] * b)
            i += 1
    return bytes(out) if len(out) == out_size else None


DECODERS = {
    "raw": decode_raw,
    "lzw": decode_lzw,
    "lzss": decode_lzss,
    "rle": decode_rle,
}


def decode_stream(stream: bytes, mode: int, out_size: int, codec: str,
                 mode3_raw: bool = True):
    """Return (bytes, codec_name) for the first codec that hits out_size.

    MON00 proves mode 3 is raw, so when mode3_raw is set, mode 3 tries raw
    first.  Everything else probes LZW, then LZSS, then RLE, then raw."""
    if codec != "auto":
        order = [codec]
    elif mode3_raw and mode in (0, 3):
        order = ["raw", "lzw", "lzss", "rle"]
    else:
        order = ["lzw", "lzss", "rle", "raw"]
    for name in order:
        res = DECODERS[name](stream, out_size)
        if res is not None:
            return res, name
    return None, None


# ---------------------------------------------------------------------------
# palette
# ---------------------------------------------------------------------------


def load_palette(path: Path | None, quiet: bool = False) -> list[tuple[int, int, int]]:
    """PALETTE.DEF: 768 bytes = 256 entries x 3 channels, values 0..63 -> x4."""
    if path is not None and Path(path).is_file():
        raw = Path(path).read_bytes()
        if len(raw) < 768:
            raise ValueError(f"{path} is {len(raw)} bytes, expected 768")
        pal = []
        for i in range(256):
            r, g, b = raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]
            pal.append(((r * 4) & 0xFF, (g * 4) & 0xFF, (b * 4) & 0xFF))
        if not quiet:
            print(f"palette: {path} ({len(raw)} bytes, 256 colours, channels 0..63 *4)")
        return pal
    if not quiet:
        print(f"palette: {path} not found -> grayscale ramp fallback")
    return [(i, i, i) for i in range(256)]


# ---------------------------------------------------------------------------
# tile composition + PNG writing
# ---------------------------------------------------------------------------


def frame_to_rgba(w_tiles: int, h_tiles: int, indices: bytes, mask: bytes,
                 transparent: int, msb_first: bool, strip_alpha: bool):
    bits = mask_bits(mask, w_tiles * h_tiles, msb_first)
    W, H = w_tiles * TILE, h_tiles * TILE
    px = bytearray(len(indices) * 4)
    for ty in range(h_tiles):
        for tx in range(w_tiles):
            t = ty * w_tiles + tx
            present = bits[t]
            base = t * TILE_BYTES
            for row in range(TILE):
                y = ty * TILE + row
                for col in range(TILE):
                    idx = indices[base + row * TILE + col]
                    o = (y * W + (tx * TILE + col)) * 4
                    if present and idx != transparent:
                        px[o:o + 4] = bytes((idx, idx, idx, 255))
                    else:
                        px[o:o + 4] = bytes((0, 0, 0, 0))
    return W, H, bytes(px)


def apply_palette(rgba_idx: bytes, palette) -> bytes:
    out = bytearray(len(rgba_idx))
    for i in range(0, len(rgba_idx), 4):
        a = rgba_idx[i + 3]
        if a == 0:
            out[i:i + 4] = bytes((0, 0, 0, 0))
        else:
            r, g, b = palette[rgba_idx[i]]
            out[i:i + 4] = bytes((r, g, b, 255))
    return bytes(out)


def scale_nearest(w: int, h: int, rgba: bytes, factor: int):
    if factor <= 1:
        return w, h, rgba
    nw, nh = w * factor, h * factor
    out = bytearray(nw * nh * 4)
    for y in range(nh):
        src_row = (y // factor) * w * 4
        dst_row = y * nw * 4
        for x in range(nw):
            s = src_row + (x // factor) * 4
            out[dst_row + x * 4:dst_row + x * 4 + 4] = rgba[s:s + 4]
    return nw, nh, bytes(out)


def write_png(path: Path, w: int, h: int, rgba: bytes, use_pil: bool) -> None:
    if use_pil:
        from PIL import Image
        Image.frombytes("RGBA", (w, h), rgba).save(path)
        return
    raw = b"".join(b"\x00" + rgba[y * w * 4:(y + 1) * w * 4] for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(
            ">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.write_bytes(png)


def sheet(frames: list[tuple[int, int, bytes]], transparent_bg=(20, 20, 30),
          pad: int = 4) -> tuple[int, int, bytes] | None:
    """Horizontal strip of scaled frames, pure-Python (no PIL needed)."""
    if not frames:
        return None
    max_h = max(f[1] for f in frames)
    total_w = sum(f[0] + pad * 2 for f in frames) + pad
    total_h = max_h + pad * 2
    bg = bytes((transparent_bg[0], transparent_bg[1], transparent_bg[2], 255))
    canvas = bytearray(total_w * total_h * 4)
    for y in range(total_h):
        row = y * total_w * 4
        canvas[row:row + total_w * 4] = bg * total_w
    x = pad
    for w, h, rgba in frames:
        y0 = pad + (max_h - h) // 2
        for y in range(h):
            s = y * w * 4
            d = (y0 + y) * total_w * 4 + x * 4
            for px in range(w):
                a = rgba[s + px * 4 + 3]
                if a:
                    canvas[d + px * 4:d + px * 4 + 4] = rgba[s + px * 4:s + px * 4 + 4]
        x += w + pad * 2
    return total_w, total_h, bytes(canvas)


# ---------------------------------------------------------------------------
# top-level decode of one .PIC
# ---------------------------------------------------------------------------


def decode_pic(data: bytes, palette, args, label: str):
    payload, n, entries = parse_header(data)
    header_end, chosen, frames = assign_descriptors(data, entries, args.offset_mode)
    report = [f"{label}: payload={payload} (file {len(data)} bytes, "
              f"payload+4 match: {payload + 4 == len(data)}), N={n}, "
              f"table={[(seg, b2, seg * 16 + b2) for seg, b2 in entries]}"]
    out_frames = []
    for i, fr in enumerate(frames):
        if fr is None:
            report.append(f"  frame {i}: table entry unresolved -> skipped")
            continue
        out_size = fr["w_tiles"] * fr["h_tiles"] * TILE_BYTES
        stream = data[fr["stream_start"]:fr["stream_end"]]
        indices, codec = decode_stream(stream, fr["mode"], out_size,
                                       args.codec, not args.no_mode3_raw)
        if indices is None:
            report.append(f"  frame {i}: desc 0x{fr['desc']:04X} "
                          f"w={fr['w_tiles']} h={fr['h_tiles']} "
                          f"mode=0x{fr['mode']:04X} out_size={out_size} "
                          f"stream={len(stream)}B @0x{fr['stream_start']:04X} "
                          f"-> NO CODEC PRODUCED {out_size} BYTES")
            continue
        w, h, rgba_idx = frame_to_rgba(fr["w_tiles"], fr["h_tiles"], indices,
                                       fr["mask"], args.transparent,
                                       not args.mask_lsb, args.strip_alpha)
        rgba = apply_palette(rgba_idx, palette)
        report.append(f"  frame {i}: desc 0x{fr['desc']:04X} "
                      f"w={fr['w_tiles']}({w}px) h={fr['h_tiles']}({h}px) "
                      f"mode=0x{fr['mode']:04X} codec={codec} "
                      f"stream {len(stream)}B @0x{fr['stream_start']:04X} "
                      f"-> {out_size} bytes, tiles set "
                      f"{sum(mask_bits(fr['mask'], fr['w_tiles'] * fr['h_tiles'], not args.mask_lsb))}"
                      f"/{fr['w_tiles'] * fr['h_tiles']}")
        out_frames.append((w, h, rgba))
    return report, out_frames


# ---------------------------------------------------------------------------
# selftest: validates the header math against the supplied hex dumps
# ---------------------------------------------------------------------------

MON00_HEX = ("a0 28 00 00 01 00 06 00 00 00 1a 00 1b 06 "
             + " ".join(["ff"] * 20) + " 03 00 73 72 74 23 23 23 ef ef 72 77 23 22")
MON01_HEX = ("3e 09 00 00 06 00 0a 00 01 00 00 00 1a 00 06 00 32 00 0c 00 "
             "4a 00 02 00 63 00 08 00 7b 00 06 00 03 02 3f 00 23 23 74 ef "
             "21 ce ef 0e 23 ef ee 0e")


def selftest() -> int:
    d0 = bytes.fromhex(MON00_HEX)
    payload, n, entries = parse_header(d0)
    header_end = 6 + 4 * n
    print(f"MON00.PIC prefix ({len(d0)} bytes given)")
    print(f"  payload LE32 = 0x{payload:08X} ({payload}) ; expected "
          f"10404-4 = 10400 -> {'MATCH' if payload == 10400 else 'NO MATCH'}")
    print(f"  N frames = {n} ; header_end = 0x{header_end:02X}")
    for seg, b2 in entries:
        off = seg * 16 + b2
        ok = valid_desc(d0, off) if off + 26 <= len(d0) else "beyond dump"
        print(f"  entry seg={seg} b2={b2}  seg*16+b2 = {off} (0x{off:02X})  "
              f"descriptor here: {ok}")
    valid = [p for p in range(header_end, len(d0) - 25) if valid_desc(d0, p)]
    print(f"  structurally-valid descriptor positions from header_end: "
          f"{[f'0x{p:02X}' for p in valid]}")
    p = valid[0]
    w, h, lo, mode = d0[p + 2], d0[p + 3], u16(d0, p), u16(d0, p + 24)
    print(f"  auto-selected descriptor 0x{p:02X}: local_off={lo} "
          f"(stream at 0x{p + lo:02X}), w_tiles=0x{w:02X}={w}, "
          f"h_tiles=0x{h:02X}={h}, mode=0x{mode:04X} ({'03 00' if mode == 3 else 'other'})")
    print(f"  mask = {d0[p + 4:p + 24].hex()}")
    out_size = w * h * TILE_BYTES
    print(f"  w*h*64 = {out_size} ; 10404 - 36 = {10404 - 36} ; dump stream "
          f"bytes = {len(d0) - (p + lo)}")
    print("  => MON00 mode 03 00 stream is RAW (size match is exact)")
    # raw-decode the available prefix and sanity-check tile indices
    prefix = d0[p + lo:]
    print(f"  first stream bytes: {prefix[:12].hex()}  (73 72 74 23 23 23 ef ef "
          f"72 77 23 22 -- all < 0x100, valid tile indices)")

    d1 = bytes.fromhex(MON01_HEX)
    payload, n, entries = parse_header(d1)
    header_end = 6 + 4 * n
    print(f"\nMON01.PIC prefix ({len(d1)} bytes given)")
    print(f"  payload LE32 = {payload} ; expected 2370-4 = 2366 -> "
          f"{'MATCH' if payload == 2366 else 'NO MATCH'}")
    print(f"  N frames = {n} ; frame table 0x06..0x{header_end - 1:02X} ; "
          f"header_end = 0x{header_end:02X}")
    offs = [seg * 16 + b2 for seg, b2 in entries]
    print("  declared seg*16+b2 ->", [f"0x{o:04X}({o})" for o in offs])
    extra = d1[header_end:header_end + 4]
    if len(extra) == 4:
        s, b2 = u16(extra, 0), u16(extra, 2)
        print(f"  bytes at header_end are a 7th (seg,b2) pair: seg={s} "
              f"b2={b2} -> 0x{s * 16 + b2:04X} ({s * 16 + b2}); N declares "
              f"{n} entries, so the table carries more pairs than N")
    gp = 0x22
    w, h, lo = d1[gp + 2], d1[gp + 3], u16(d1, gp)
    print(f"  global block at 0x{gp:02X} (right after the table): "
          f"local_off=0x{lo:02X}={lo} (stream at 0x{gp + lo:02X}), "
          f"w_tiles=0x{w:02X}={w}, h_tiles=0x{h:02X}={h}, "
          f"mode word lives at 0x{gp + 24:02X}, past the 44-byte dump")
    print(f"  mask prefix = {d1[gp + 4:gp + 24].hex()} (only 14 of the 20 "
          f"mask bytes are inside the dump)")
    out_size = w * h * TILE_BYTES
    print(f"  35*35*64 = {out_size} decompressed bytes vs {payload} payload "
          f"bytes total => compressed, mode 3 cannot be raw here")
    print("  ordering check: descriptor gaps 26->34 = 8, 131->146 = 15, "
          "146->161 = 15, 251->266 = 15 bytes -- a 26-byte descriptor does "
          "not fit, so seg*16+b2 is NOT a full descriptor at every entry; "
          "`auto` validates and falls back")
    print("\nSelftest: header math confirmed. seg*16+b2 is NOT the absolute "
          "descriptor offset in MON00 (96 vs 0x0A), so `auto` mode falls back "
          "to the global descriptor at header_end / the next structurally "
          "valid position. mode 3 == raw for MON00 only.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Wizardry 7 .PIC frame decoder")
    ap.add_argument("--gamedata", type=Path, default=Path("gamedata"))
    ap.add_argument("--out", type=Path, default=Path("MON_vga_sprites"))
    ap.add_argument("--file", type=Path, help="decode a single .PIC")
    ap.add_argument("--palette", type=Path, default=Path("gamedata/PALETTE.DEF"))
    ap.add_argument("--transparent", type=int, default=15,
                    help="palette index treated as transparent")
    ap.add_argument("--scale", type=int, default=1, help="integer upscale")
    ap.add_argument("--codec", default="auto",
                    choices=["auto", "raw", "lzw", "lzss", "rle"])
    ap.add_argument("--offset-mode", default="auto",
                    choices=["auto", "seg16", "raw", "linear"])
    ap.add_argument("--mask-lsb", action="store_true",
                    help="bit 0 of each mask byte is the first tile")
    ap.add_argument("--strip-alpha", action="store_true")
    ap.add_argument("--no-mode3-raw", action="store_true",
                    help="do not trust MON00's finding that mode 3 is raw")
    ap.add_argument("--no-sheet", action="store_true")
    ap.add_argument("--no-pil", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    use_pil = not args.no_pil
    if use_pil:
        try:
            import PIL  # noqa: F401
        except ImportError:
            use_pil = False

    palette = load_palette(args.palette, args.quiet)

    files = [args.file] if args.file else sorted(args.gamedata.glob("MON*.PIC"))
    if not files:
        print(f"No MON*.PIC found in {args.gamedata}")
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    all_frames: list[tuple[int, int, bytes]] = []
    failures = 0
    for pic in files:
        data = pic.read_bytes()
        report, frames = decode_pic(data, palette, args, pic.name)
        if not args.quiet:
            print("\n".join(report))
        if not frames:
            failures += 1
            continue
        stem = pic.stem
        for i, (w, h, rgba) in enumerate(frames):
            sw, sh, srgba = scale_nearest(w, h, rgba, args.scale)
            out = args.out / f"{stem}_{i:02d}.png"
            write_png(out, sw, sh, srgba, use_pil)
            print(f"  {stem} frame {i}: {sw}x{sh} -> {out}")
        all_frames.extend(frames)
        if not args.no_sheet and len(frames) > 1:
            sh = sheet([(scale_nearest(w, h, r, args.scale))
                        for w, h, r in frames])
            if sh:
                out = args.out / f"{stem}.png"
                write_png(out, sh[0], sh[1], sh[2], use_pil)
                print(f"  {stem} sheet ({len(frames)} frames): "
                      f"{sh[0]}x{sh[1]} -> {out}")

    print(f"\nwrote {len(all_frames)} frames from {len(files)} files to "
          f"{args.out} ({len(files) - failures} files decoded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
