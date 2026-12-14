#!/usr/bin/env python3
"""
extract_wiz7_map_blocks.py — Wizardry 7 SCENARIO.DBS map-block extractor
=========================================================================

Part 1 is the EXACT block-identification scanner lifted out of
`scenario_viewer.py` (the routine that reports "70 data blocks"), run on
`gamedata/SCENARIO.DBS`: it prints the offset, end and size of every block.

Part 2 probes the Wizardry 6/7 map-record landmarks inside those blocks:

    +0x60   first 2-bit wall plane   (0xC0 = 192 bytes, 4 packed 2-bit cells/byte)
    +0x120  second 2-bit wall plane  (0xC0 = 192 bytes)
    +0x1E0  block origin table, entry 1 (uint16 LE)
    +0x1EC  block origin table, entry 2 (uint16 LE)

A full map record needs at least 0x1EE (496) bytes, and consecutive records sit
at a fixed pitch — 0x1F0 (496 B) for full blocks, 0x120 (288 B) for the event
blocks. Detection is done two ways:

  PITCH SCAN (primary): records are pitch-aligned, so we try every grid anchor
  within one pitch, sum landmark scores over the grid, and take the alignment
  with the best aggregate. This is robust: a shifted window looks good at one
  offset but breaks the pitch everywhere else.

  SIGNATURE SCAN (secondary): every offset in the window is scored, winners
  are deduped at the pitch, catching irregular spacing.

Why not probe straight from each block start: the scanner closes a block on any
zero run > 32 bytes, and 2-bit wall planes contain long all-zero runs (open
floors), so one real record can be SPLIT across two scanner blocks, and several
records can be merged into one block. Hits are attributed to the block that
contains the record base.

Usage:
    python extract_wiz7_map_blocks.py gamedata/SCENARIO.DBS
    python extract_wiz7_map_blocks.py gamedata/SCENARIO.DBS --pitches 0x120
    python extract_wiz7_map_blocks.py gamedata/SCENARIO.DBS --full --flush-tail
    python extract_wiz7_map_blocks.py gamedata/SCENARIO.DBS --dump --json map_blocks.json

Fidelity to scenario_viewer.py:
  * `identify_graphic_sections` is byte-for-byte the original logic: window
    0x9409 .. MONSTER_TABLE_OFFSET (0x154E6); a block closes only on a zero gap
    > 32 bytes; blocks longer than 16 bytes are recorded.
  * The original scanner never emits a trailing run ending exactly at the
    window bound. --flush-tail adds that run (flagged as such).
"""

import argparse
import csv
import json
import struct
import sys
from pathlib import Path

# ── Constants verbatim from scenario_viewer.py ─────────────────────────────
SECTION_START        = 0x9409     # "Graphic & Map Data" window start
MONSTER_TABLE_OFFSET = 0x154E6    # scanner end bound (W6 monster table in the viewer)
GAP_THRESHOLD        = 32         # min zero gap that CLOSES a block  (original: `gap > 32`)
MIN_BLOCK_LEN        = 16         # min block length recorded         (original: `block_len > 16`)

# ── Wizardry 6/7 map-record landmarks (relative to a record base) ──────────
WALL_PLANE_A = 0x060    # 2-bit wall plane 1
WALL_PLANE_B = 0x120    # 2-bit wall plane 2
ORIGIN_X     = 0x1E0    # block origin table, entry 1 (u16 LE)
ORIGIN_Z     = 0x1EC    # block origin table, entry 2 (u16 LE)
RECORD_MIN   = 0x1EE    # bytes required for all four landmarks
DEFAULT_PITCHES = "0x1F0,0x120"   # 496-byte full blocks, 288-byte event blocks
MAX_ORIGIN   = 512      # plausible block-origin coordinate range

# ── Helpers verbatim from scenario_viewer.py ───────────────────────────────
def u8(buf, off):  return buf[off]
def s8(buf, off):  return struct.unpack_from('<b', buf, off)[0]
def u16(buf, off): return struct.unpack_from('<H', buf, off)[0]
def s16(buf, off): return struct.unpack_from('<h', buf, off)[0]
def u32(buf, off): return struct.unpack_from('<I', buf, off)[0]


# ── EXACT scanner from scenario_viewer.py ─────────────────────────────────
def identify_graphic_sections(data: bytes,
                              section_start: int = SECTION_START,
                              section_end: int = MONSTER_TABLE_OFFSET) -> list[dict]:
    """
    Verbatim copy of `identify_graphic_sections()` from scenario_viewer.py —
    the routine that reports the 70 data blocks — with the window bounds
    exposed as parameters (defaults reproduce the original 0x9409..0x154E6).
    """
    sections = []
    in_block = False
    block_start = 0
    for off in range(section_start, section_end):
        b = data[off]
        if b != 0 and not in_block:
            in_block = True
            block_start = off
        elif b == 0 and in_block:
            # Check if this is just a brief gap
            gap = 0
            while off + gap < section_end and data[off + gap] == 0:
                gap += 1
            if gap > GAP_THRESHOLD:
                # End of a data block
                block_len = off - block_start
                if block_len > MIN_BLOCK_LEN:
                    sections.append({
                        "offset": f"0x{block_start:06x}",
                        "end":    f"0x{off:06x}",
                        "length": block_len,
                        "desc":   "binary data block (tiles/events/tables)"
                    })
                in_block = False

    return sections


def trailing_block(data: bytes, section_start: int, section_end: int) -> dict | None:
    """The last non-zero run that ends exactly at section_end: the original
    scanner never closes it, so it never appears in the 70-block list."""
    i = section_end - 1
    while i >= section_start and data[i] == 0:
        i -= 1
    if i < section_start:
        return None
    j = i
    while j >= section_start and data[j] != 0:
        j -= 1
    j += 1
    ln = i - j + 1
    if ln <= MIN_BLOCK_LEN:
        return None
    return {
        "offset": f"0x{j:06x}",
        "end":    f"0x{section_end:06x}",
        "length": ln,
        "desc":   "trailing run to window bound (not emitted by original scanner)",
    }


# ── 2-bit wall-plane heuristic (prefix-sum accelerated) ─────────────────────
_LOW_TABLE  = bytes(1 if i < 0x40 else 0 for i in range(256))   # high nibble == 0
_MID_TABLE  = bytes(1 if i < 0xC0 else 0 for i in range(256))
_ZERO_TABLE = bytes(1 if i == 0x00 else 0 for i in range(256))


def build_prefixes(win: bytes):
    """Prefix counts of low (<0x40) / mid (<0xC0) / zero / identical-neighbour bytes."""
    n = len(win)
    low_b  = win.translate(_LOW_TABLE)
    mid_b  = win.translate(_MID_TABLE)
    zero_b = win.translate(_ZERO_TABLE)
    low  = [0] * (n + 1)
    mid  = [0] * (n + 1)
    zero = [0] * (n + 1)
    runs = [0] * (n + 1)
    for i in range(n):
        low[i + 1]  = low[i]  + low_b[i]
        mid[i + 1]  = mid[i]  + mid_b[i]
        zero[i + 1] = zero[i] + zero_b[i]
        runs[i + 1] = runs[i] + (1 if i > 0 and win[i] == win[i - 1] else 0)
    return low, mid, zero, runs


def plane_score(a: int, b: int, low, mid, zero, runs) -> float:
    """
    Heuristic 0.00..1.00 for region [a, b) looking like packed 2-bit wall-plane
    data (window coordinates). Packed planes store four two-bit cells per byte,
    walls are sparse (bytes lean low), and straight walls create long runs of
    identical bytes. All-zero regions score 0; all-0xFF high-byte noise clamps
    toward 0.
    """
    n = b - a
    if n < 64:
        return 0.0
    lo   = low[b]  - low[a]
    mi   = mid[b]  - mid[a]
    ze   = zero[b] - zero[a]
    ru   = runs[b] - runs[a]
    if ze == n:                      # all zeros: no walls at all
        return 0.0
    high = (n - mi) / n              # fraction of bytes >= 0xC0 (random-noise proxy)
    score = 0.45 * (lo / n) + 0.25 * (ru / n) + 0.20 * (1 - high) + 0.10 * (ze / n)
    score -= 0.35 * high
    return max(0.0, min(1.0, score))


def verdict_of(pa: float, pb: float, origin_ok: bool) -> str:
    if pa >= 0.50 and pb >= 0.50 and origin_ok:
        return "CONFIRMED"
    if pa >= 0.40 and pb >= 0.40 and origin_ok:
        return "PROBABLE"
    if pa >= 0.35 and pb >= 0.35:
        return "WEAK"
    return "no landmark"


def probe_record(data: bytes, win_base: int, base: int, limit: int,
                low, mid, zero, runs) -> dict | None:
    """Probe one candidate record base: read +0x60/+0x120 planes, +0x1E0/+0x1EC origins."""
    if base + RECORD_MIN > limit:
        return None
    a  = base - win_base
    pa = plane_score(a + WALL_PLANE_A, a + WALL_PLANE_B, low, mid, zero, runs)
    pb = plane_score(a + WALL_PLANE_B, a + ORIGIN_X, low, mid, zero, runs)
    ox = u16(data, base + ORIGIN_X)
    oz = u16(data, base + ORIGIN_Z)
    origin_ok = ox <= MAX_ORIGIN and oz <= MAX_ORIGIN
    r = {
        "base":      base,
        "plane_a":   round(pa, 3),
        "plane_b":   round(pb, 3),
        "origin_x":  ox,
        "origin_z":  oz,
        "origin_ok": origin_ok,
        "verdict":   verdict_of(pa, pb, origin_ok),
    }
    r["score"] = round(0.55 * min(pa, pb) + 0.15 * max(pa, pb) + (0.30 if origin_ok else 0.0), 3)
    return r


def grid_scan(data: bytes, win_start: int, win_end: int, pitch: int,
             low, mid, zero, runs) -> tuple[int, list[dict], float, float]:
    """
    Try every grid anchor within one pitch (records are pitch-aligned), sum the
    landmark score over the whole grid, and return the anchor with the best
    ALIGNMENT DENSITY (aggregate / grid slots). A shifted window flatters a
    single offset but breaks the pitch everywhere else, so the aggregate test is
    far stronger than picking the best single score. Normalising by slot count
    stops a sub-multiple pitch (which samples extra non-record offsets) from
    winning just by having more slots.
    """
    last = win_end - RECORD_MIN
    best_anchor, best_recs, best_total = None, [], -1.0
    best_density = -1.0
    hi = min(win_start + pitch, last + 1)
    for anchor in range(win_start, hi):
        recs = []
        total = 0.0
        for base in range(anchor, last + 1, pitch):
            r = probe_record(data, win_start, base, win_end, low, mid, zero, runs)
            if r is None:
                continue
            recs.append(r)
            if r["verdict"] != "no landmark":
                total += r["score"]
        density = total / len(recs) if recs else 0.0
        # prefer density; require at least one landmark, tiebreak on aggregate
        if density > best_density or (density == best_density and total > best_total):
            best_density, best_total, best_anchor, best_recs = density, total, anchor, recs
    return best_anchor, best_recs, best_total, best_density


def signature_scan(data: bytes, win_start: int, win_end: int, pitch: int,
                   low, mid, zero, runs) -> list[dict]:
    """Score every record base in the window at 1-byte granularity, then keep
    non-overlapping winners (distance >= pitch) ranked by score."""
    last = win_end - RECORD_MIN
    cands = []
    for base in range(win_start, last + 1):
        r = probe_record(data, win_start, base, win_end, low, mid, zero, runs)
        if r and r["verdict"] != "no landmark":
            cands.append(r)
    cands.sort(key=lambda x: (-x["score"], x["base"]))
    picked = []
    for c in cands:
        if all(abs(c["base"] - p["base"]) >= pitch for p in picked):
            picked.append(c)
    picked.sort(key=lambda x: x["base"])
    return picked


def hex_sample(data: bytes, off: int, length: int) -> list[str]:
    lines = []
    for i in range(0, length, 16):
        chunk = data[off + i:off + i + 16]
        if chunk:
            lines.append(f"      {off + i:06x}: " + " ".join(f"{b:02x}" for b in chunk))
    return lines


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Run the scenario_viewer.py block scanner on Wizardry 7 SCENARIO.DBS "
                    "and locate the +0x60/+0x120 wall planes and +0x1E0/+0x1EC origin tables.")
    ap.add_argument("dbs_path", nargs="?", default="gamedata/SCENARIO.DBS",
                    help="path to SCENARIO.DBS (default: gamedata/SCENARIO.DBS)")
    ap.add_argument("--start", type=lambda x: int(x, 0), default=SECTION_START,
                    help=f"scanner window start (default 0x{SECTION_START:x})")
    ap.add_argument("--end", type=lambda x: int(x, 0), default=MONSTER_TABLE_OFFSET,
                    help=f"scanner window end (default 0x{MONSTER_TABLE_OFFSET:x}, the W6 "
                         "monster-table bound used by scenario_viewer.py)")
    ap.add_argument("--full", action="store_true",
                    help="scan window to end of file (use if the W7 layout differs from W6)")
    ap.add_argument("--pitches", default=DEFAULT_PITCHES,
                    help="record pitches to test, comma-separated (default 0x1F0,0x120)")
    ap.add_argument("--no-signature", action="store_true",
                    help="skip the free-form signature scan (pitch grids only)")
    ap.add_argument("--flush-tail", action="store_true",
                    help="also emit the trailing run that ends exactly at the window bound")
    ap.add_argument("--dump", action="store_true",
                    help="print 16-byte hex samples at +0x60, +0x120, +0x1E0 for every hit")
    ap.add_argument("--min-score", type=float, default=0.40,
                    help="detail lines shown for hits at/above this combined score")
    ap.add_argument("--json", help="write results as JSON")
    ap.add_argument("--csv", help="write results as CSV")
    args = ap.parse_args()

    p = Path(args.dbs_path)
    if not p.is_file():
        sys.exit(f"File not found: {p}")

    data = p.read_bytes()
    win_end = len(data) if args.full else min(len(data), args.end)
    win_start = min(args.start, win_end)
    pitches = [int(x, 0) for x in args.pitches.split(",") if x.strip()]

    print("=" * 78)
    print("  WIZARDRY 7 SCENARIO.DBS — map-block scanner (logic from scenario_viewer.py)")
    print("=" * 78)
    print(f"Reading: {p}  ({len(data):,} bytes)")
    print(f"Scanner window: 0x{win_start:06x} - 0x{win_end:06x}  ({win_end - win_start:,} bytes)")
    print(f"Landmarks: wall planes +0x{WALL_PLANE_A:x} / +0x{WALL_PLANE_B:x}; "
          f"origin tables +0x{ORIGIN_X:x} / +0x{ORIGIN_Z:x}")
    print(f"Pitches tested: " + ", ".join(f"0x{q:x} ({q} B)" for q in pitches) + "\n")

    # ── 1. EXACT scanner from scenario_viewer.py ──
    blocks = identify_graphic_sections(data, win_start, win_end)
    if args.flush_tail:
        t = trailing_block(data, win_start, win_end)
        if t:
            blocks.append(t)
    print(f"Scanner identified {len(blocks)} data blocks\n")

    win = data[win_start:win_end]
    prefixes = build_prefixes(win)
    low, mid, zero, runs = prefixes

    # ── 2. Pitch-grid detection (primary) ──
    print("-" * 78)
    print("  PITCH SCAN — best grid alignment per pitch")
    print("-" * 78)
    grid_results = {}
    for q in pitches:
        anchor, recs, total, density = grid_scan(data, win_start, win_end, q, low, mid, zero, runs)
        hits = [r for r in recs if r["verdict"] != "no landmark"]
        conf = [r for r in hits if r["verdict"] == "CONFIRMED"]
        grid_results[q] = (anchor, recs, hits, total, density)
        if anchor is None:
            print(f"  pitch 0x{q:x}: no grid fit")
            continue
        print(f"  pitch 0x{q:x} ({q} B): anchor 0x{anchor:06x}  density={density:.4f}  "
              f"aggregate={total:.2f}  grid slots={len(recs)}  landmark={len(hits)}  "
              f"CONFIRMED={len(conf)}")
    if not grid_results:
        sys.exit("no pitch produced a usable grid")
    best_pitch = max(grid_results, key=lambda q: grid_results[q][4])
    anchor, recs, hits, total, density = grid_results[best_pitch]
    print(f"\n  selected pitch 0x{best_pitch:x} (anchor 0x{anchor:06x}, "
          f"aggregate {total:.2f}, density {density:.4f})\n")

    # ── 3. Signature scan (secondary) ──
    extra = []
    if not args.no_signature:
        extra = signature_scan(data, win_start, win_end, best_pitch, low, mid, zero, runs)
        seen = {h["base"] for h in hits}
        extra = [x for x in extra if x["base"] not in seen]
        print(f"  signature scan: {len(extra)} extra hit(s) outside the chosen grid\n")

    all_hits = sorted(hits + extra, key=lambda x: x["base"])

    # ── 4. Attribute hits to scanner blocks ──
    per_block = {i: [] for i in range(1, len(blocks) + 1)}
    for h in all_hits:
        h["block"] = None
        for i, blk in enumerate(blocks, 1):
            s = int(blk["offset"], 16); e = int(blk["end"], 16)
            if s <= h["base"] < e:
                h["block"] = i
                per_block[i].append(h)
                break

    print("-" * 78)
    print(f"  {'#':>3s}  {'START':>10s}  {'END':>10s}  {'SIZE':>7s}  MAP RECORDS INSIDE THIS BLOCK")
    print("-" * 78)
    for i, blk in enumerate(blocks, 1):
        s = int(blk["offset"], 16); e = int(blk["end"], 16)
        recs = per_block[i]
        if recs:
            tags = ", ".join(f"@0x{x['base']:06x}({x['verdict']})" for x in recs)
        elif e - s < RECORD_MIN:
            tags = "too short for a 0x1EE record"
        else:
            tags = "no wall-plane landmark"
        print(f"  {i:>3d}  0x{s:06x}  0x{e:06x}  {e - s:>7d}  {tags}")

    # ── 5. Detail for scored hits ──
    print("\n" + "-" * 78)
    print(f"  DETAIL (hits scoring >= --min-score {args.min_score})")
    print("-" * 78)
    confirmed, probable = [], []
    for h in all_hits:
        if h["score"] < args.min_score:
            continue
        blk = f"block #{h['block']}" if h["block"] else "outside emitted blocks"
        print(f"\n  record 0x{h['base']:06x}  [{blk}]  plane+0x60={h['plane_a']:.2f} "
              f"plane+0x120={h['plane_b']:.2f} origin+0x1E0={h['origin_x']} "
              f"origin+0x1EC={h['origin_z']} score={h['score']:.2f} -> {h['verdict']}")
        if h["verdict"] == "CONFIRMED":
            confirmed.append(h["base"])
        elif h["verdict"] == "PROBABLE":
            probable.append(h["base"])
        if args.dump:
            print("      +0x60 wall plane sample:")
            print("\n".join(hex_sample(data, h["base"] + WALL_PLANE_A, 32)))
            print("      +0x120 wall plane sample:")
            print("\n".join(hex_sample(data, h["base"] + WALL_PLANE_B, 32)))
            print("      +0x1E0 origin table sample:")
            print("\n".join(hex_sample(data, h["base"] + ORIGIN_X, 16)))

    # ── 6. Summary ──
    print("\n" + "=" * 78)
    print("  SUMMARY")
    print("=" * 78)
    print(f"  Scanner blocks:            {len(blocks)}")
    print(f"  Landmark records (grid):   {len(hits)} at pitch 0x{best_pitch:x}")
    print(f"  Landmark records (extra):  {len(extra)}")
    print(f"  CONFIRMED map records:     {len(confirmed)}")
    print(f"  PROBABLE map records:      {len(probable)}")
    blocks_with_hits = sum(1 for i in per_block if per_block[i])
    print(f"  Blocks containing records: {blocks_with_hits} of {len(blocks)}")
    if confirmed:
        print("  Confirmed record bases:    " + ", ".join(f"0x{b:06x}" for b in confirmed))
    if probable:
        print("  Probable record bases:     " + ", ".join(f"0x{b:06x}" for b in probable))

    # ── 7. Optional exports ──
    flat = []
    for i, blk in enumerate(blocks, 1):
        s = int(blk["offset"], 16); e = int(blk["end"], 16)
        recs = per_block[i]
        if not recs:
            flat.append({"block": i, "block_start": f"0x{s:06x}", "block_end": f"0x{e:06x}",
                         "block_len": e - s, "record_base": None, "plane_a": None,
                         "plane_b": None, "origin_x": None, "origin_z": None,
                         "verdict": "no landmark"})
        for x in recs:
            flat.append({"block": i, "block_start": f"0x{s:06x}", "block_end": f"0x{e:06x}",
                         "block_len": e - s, "record_base": f"0x{x['base']:06x}",
                         "plane_a": x["plane_a"], "plane_b": x["plane_b"],
                         "origin_x": x["origin_x"], "origin_z": x["origin_z"],
                         "verdict": x["verdict"]})

    if args.json:
        Path(args.json).write_text(json.dumps(flat, indent=2), encoding="utf-8")
        print(f"\n  JSON -> {args.json}")
    if args.csv:
        fields = ["block", "block_start", "block_end", "block_len", "record_base",
                  "plane_a", "plane_b", "origin_x", "origin_z", "verdict"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(flat)
        print(f"  CSV  -> {args.csv}")


if __name__ == "__main__":
    main()
