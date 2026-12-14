from dataclasses import dataclass
from typing import List, Optional

MASK_BYTES   = 20
MAX_TILES    = MASK_BYTES * 8     # 160 tiles
TILE         = 8
TILE_BYTES   = TILE * TILE        # 64 bytes = 8x8 indexed
HEADER_SIZE  = 10


def _le16(b: bytes, o: int) -> int: return int.from_bytes(b[o:o+2], "little")
def _le32(b: bytes, o: int) -> int: return int.from_bytes(b[o:o+4], "little")


@dataclass
class Frame:
    index: int
    offset: int
    w_tiles: int
    h_tiles: int
    pixels: List[int]            # row-major indexed bytes, w_tiles*8 x h_tiles*8
    mask_bits: List[int]         # 160-bit presence list, tile-index order


@dataclass
class Pic:
    payload_size: int
    n_frames: int
    param: int                   # 0x06..0x07 width/param
    n_anims: int                 # 0x08..0x09 anim count M
    frame_table: List[int]       # resolved absolute offsets
    base: int                    # frame table addressing base that validated
    mask_bit_order: str
    frames: List[Frame]


def _mask_bits(mask: bytes, bit_order: str) -> List[int]:
    n = len(mask) * 8
    out = []
    for i in range(n):
        byte, bit = (i >> 3, i & 7) if bit_order == "lsb" else (i >> 3, 7 - (i & 7))
        out.append((mask[byte] >> bit) & 1)
    return out


def _validate_base(buf: bytes, offsets: List[int], base: int,
                   n_frames: int, bit_order: str) -> Optional[List[Frame]]:
    """Return frames if `base` makes every frame consistent, else None."""
    frames = []
    for i in range(n_frames):
        p = base + offsets[i]
        if p + 2 + MASK_BYTES > len(buf):          # need w,h + mask
            return None
        w, h = buf[p], buf[p+1]
        if w == 0 or h == 0 or w * h > MAX_TILES:
            return None
        mask = buf[p+2 : p+2+MASK_BYTES]
        bits = _mask_bits(mask, bit_order)
        present = sum(bits)
        if present != w * h:                        # mask must match tile count
            return None
        data_start = p + 2 + MASK_BYTES
        need = data_start + present * TILE_BYTES
        if need > len(buf):
            return None
        px = [0] * (w * TILE) * (h * TILE)
        for t in range(w * h):
            if bits[t]:
                src = data_start + (t * TILE_BYTES)
                tx, ty = t % w, t // w
                for row in range(TILE):
                    dst_row = (ty * TILE + row) * (w * TILE) + tx * TILE
                    px[dst_row:dst_row + TILE] = list(buf[src + row*TILE :
                                                          src + row*TILE + TILE])
        frames.append(Frame(i, offsets[i], w, h, px, bits))
    return frames


def decode_wiz7_mon_pic(pic_bytes: bytes, palette_def_bytes: bytes,
                        transparent_index: int = 0,
                        mask_bit_order: str = "lsb",
                        frame_base: Optional[int] = None) -> Pic:
    """
    Decode Wizardry 7 MONxx.PIC.
    Header: 0x00 LE32 payload (file_size-4), 0x04 LE16 N frames,
            0x06 LE16 width/param, 0x08 LE16 M anims,
            0x0A N pairs (seg LE16, b2 LE16) -> offset = seg*16 + b2.
    Frame: w_tiles u8, h_tiles u8, 20-byte tile presence mask,
           64 bytes per PRESENT 8x8 tile (indexed, row-major).
    No RLE/LZW: the mask is the sparse encoding; absent tiles cost 0 bytes.
    palette_def_bytes: 256*3 RGB, 256*4 RGB+intensity, or empty.
    """
    b = bytes(pic_bytes)
    if len(b) < HEADER_SIZE:
        raise ValueError("PIC too short for header")
    payload, n_frames, param, n_anims = (
        _le32(b, 0), _le16(b, 4), _le16(b, 6), _le16(b, 8))

    if len(b) != payload + 4:
        # Tolerate trailing padding, reject short files.
        if len(b) < payload + 4:
            raise ValueError(f"truncated: payload={payload}, file={len(b)}")

    table_start = HEADER_SIZE
    if table_start + 4 * n_frames > len(b):
        raise ValueError("frame table beyond EOF")
    offsets = []
    for i in range(n_frames):
        seg, b2 = _le16(b, table_start + 4*i), _le16(b, table_start + 4*i + 2)
        offsets.append(seg * 16 + b2)

    # 16-bit far addressing: offsets are relative to the loaded block.
    # Try the plausible bases and keep the one that validates.
    table_end = table_start + 4 * n_frames
    candidates = ([frame_base] if frame_base is not None
                  else [table_end, table_start, 4, 0])
    best = None
    for base in candidates:
        for order in ([mask_bit_order] if frame_base is not None
                      else ["lsb", "msb"]):
            fr = _validate_base(b, offsets, base, n_frames, order)
            if fr is not None and best is None:
                best = (base, order, fr)
                break
    if best is None:
        raise ValueError("no addressing base / mask bit order validated all frames")

    base, order, frames = best
    return Pic(payload, n_frames, param, n_anims, offsets, base, order, frames)


def frame_rgb(pic: Pic, frame_index: int,
             palette_def_bytes: bytes, transparent_index: int = 0) -> List[tuple]:
    """Indexed frame -> RGB list; tiles absent from the mask stay None (transparent)."""
    f = pic.frames[frame_index]
    width = f.w_tiles * TILE
    pal = palette_def_bytes
    stride = 0
    if pal:
        if len(pal) % 256 == 0:
            stride = len(pal) // 256            # 3 = RGB, 4 = RGB+intensity
    out = []
    mask = f.mask_bits
    w = f.w_tiles
    for y in range(f.h_tiles * TILE):
        ty = y // TILE
        for x in range(width):
            tx = x // TILE
            t = ty * w + tx
            if not mask[t]:
                out.append(None)                # not blitted -> background shows
                continue
            idx = f.pixels[y * width + x]
            if stride == 0:
                out.append((idx, idx, idx))
            else:
                r, g, bl = pal[idx*stride], pal[idx*stride+1], pal[idx*stride+2]
                if stride == 4:                 # intensity scaling (VGA brightness)
                    k = pal[idx*stride+3]
                    r, g, bl = (r * k) // 255, (g * k) // 255, (bl * k) // 255
                out.append((r, g, bl))
    return out


def blit_vga(frame: Frame, pic: Pic, video: bytearray, fb_base: int,
            screen_w: int, screen_y: int, screen_x: int,
            dst_base: int = 0xA000, chain4: bool = False,
            transparent_index: int = 0) -> None:
    """
    Reproduce the 16-bit blit math.
    mode 13h  : screen_w=320, chain4=False -> addr = 0xA000 + y*320 + x
    mode X    : screen_w=320, chain4=True  -> addr = 0xA000 + y*80 + (x>>2), plane = x & 3
    Tiles absent from the mask are skipped, preserving the background.
    """
    w = frame.w_tiles * TILE
    mask = frame.mask_bits
    for y in range(frame.h_tiles * TILE):
        for x in range(w):
            t = (y // TILE) * frame.w_tiles + (x // TILE)
            if not mask[t]:
                continue
            idx = frame.pixels[y * w + x]
            dx, dy = screen_x + x, screen_y + y
            if chain4:
                off = dst_base + fb_base + dy * (screen_w // 4) + (dx >> 2)
                video[off] = idx
            else:
                video[dst_base + fb_base + dy * screen_w + dx] = idx