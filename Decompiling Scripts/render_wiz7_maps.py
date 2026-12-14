from __future__ import annotations

import argparse
from pathlib import Path

import pygame


# Wizardry 7 map records live in SCENARIO.DBS (368,320 bytes = 0x5A000).
# These are CONFIRMED record base offsets, so base lookup is a table, not
# header + map_id * uniform_stride. Bases are NOT evenly spaced.
DBS_PATH = Path("gamedata/SCENARIO.DBS")

CONFIRMED_BASES = [
    0x00940E,
    0x0094E7,
    0x009611,
    0x009884,
    0x0098C7,
    0x009A88,
    0x009AB7,
    0x009CA7,
    0x009CC5,
    0x009EBA,
    0x00A0AC,
    0x00A277,
    0x00A2EF,
    0x00AE07,
    0x00B007,
]

# Bounds guards / documentation only. The record stride is not applied here
# because SCENARIO.DBS bases come from the confirmed table above.
MAP_RECORD_SIZE = 0x0C0E
FEATURE_SIZE = 0x80  # 16x16 @ 4-bit (8x8 quadrants, row-major per quadrant)
FEATURE_GRID_OFFSETS = (0x01F8, 0x0278, 0x02F8)

# Out-of-bounds (outside every block origin) wall semantics. For SCENARIO.DBS we
# default to blocked (value 2). Add a base to this set to opt that map record
# into the known "open" OOB behaviour if you confirm it per record.
OOB_OPEN_BASES = frozenset()

MAX_FEATURE_END = max(FEATURE_GRID_OFFSETS) + FEATURE_SIZE


def load(path: Path) -> bytes:
    return path.read_bytes()


def record_base(map_index: int) -> int:
    """Base offset of the map record for CONFIRMED_BASES[map_index]."""
    return CONFIRMED_BASES[map_index]


def decode_wall_planes(data: bytes, base: int):
    """Decode WMAZE 2-bit wall planes for one map record.

    Exact layout preserved:
    - plane A (south walls): base + 0x60
    - plane B (east walls):  base + 0x120
    - 12 blocks x 8 rows x 8 cols, index = (block << 6) + (row << 3) + col
    - 4 values per byte, 2-bit fields
    """
    a_start = base + 0x60
    b_start = base + 0x120

    def get_field(start: int, idx: int) -> int:
        b = data[start + (idx // 4)]
        shift = (idx % 4) * 2
        return (b >> shift) & 0x03

    a_vals = [[[0] * 8 for _ in range(8)] for _ in range(12)]
    b_vals = [[[0] * 8 for _ in range(8)] for _ in range(12)]
    for block in range(12):
        for row in range(8):
            for col in range(8):
                idx = (block << 6) + (row << 3) + col
                a_vals[block][row][col] = get_field(a_start, idx)
                b_vals[block][row][col] = get_field(b_start, idx)
    return a_vals, b_vals


def decode_origins(data: bytes, base: int):
    """Exact block origin tables: +0x1E0 (X), +0x1EC (Y), 12 entries."""
    xs = list(data[base + 0x1E0 : base + 0x1E0 + 12])
    ys = list(data[base + 0x1EC : base + 0x1EC + 12])
    return list(zip(xs, ys))


def decode_feature_grid(data: bytes, base: int, offset_in_record: int):
    """Decode 16x16 4-bit feature map (8x8 quadrants, row-major per quadrant)."""
    f = data[base + offset_in_record : base + offset_in_record + FEATURE_SIZE]
    grid = [[0 for _ in range(16)] for _ in range(16)]
    bytes_per_q = 32
    for qy in range(2):
        for qx in range(2):
            q_idx = qy * 2 + qx
            q_base = q_idx * bytes_per_q
            for ly in range(8):
                for lx in range(8):
                    local_idx = ly * 8 + lx
                    b = f[q_base + (local_idx // 2)]
                    val = (b & 0x0F) if (local_idx % 2 == 0) else ((b >> 4) & 0x0F)
                    gx = qx * 8 + lx
                    gy = qy * 8 + ly
                    grid[gy][gx] = val
    return grid


FEATURE_COLORS = {
    0x1: (120, 210, 255),  # stairs up
    0x2: (90, 160, 255),   # stairs down
    0x3: (255, 120, 0),    # sconce
    0x4: (0, 220, 220),    # fountain
    0x5: (255, 60, 160),   # secret button
    0x6: (230, 230, 0),    # pressure plate
    0x7: (0, 200, 80),     # portcullis
    0x8: (180, 180, 255),  # shackles
    0x9: (140, 90, 255),   # niche
    0xA: (40, 120, 255),
    0xB: (255, 40, 40),
    0xC: (220, 220, 220),
    0xD: (0, 140, 255),
    0xE: (220, 0, 0),
    0xF: (200, 200, 255),
}


def draw_world_features(screen, ox, oy, cell, world_features, origins, flip_x=False, flip_y=False):
    min_x, min_y, max_x, max_y = stitched_bounds(origins)
    surf_w = max(1, (max_x - min_x) * cell)
    surf_h = max(1, (max_y - min_y) * cell)
    tmp = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

    for wx, wy, v in world_features:
        px = (wx - min_x) * cell
        py = (wy - min_y) * cell
        c = FEATURE_COLORS.get(v, (255, 255, 255))
        pygame.draw.rect(tmp, c, (px + 1, py + 1, max(1, cell - 2), max(1, cell - 2)))

    if flip_x or flip_y:
        tmp = pygame.transform.flip(tmp, flip_x, flip_y)
    screen.blit(tmp, (ox, oy))


def draw_block_features(screen, ox, oy, cell, block_features):
    for lx, ly, v in block_features:
        px = ox + lx * cell
        py = oy + ly * cell
        c = FEATURE_COLORS.get(v, (255, 255, 255))
        pygame.draw.rect(screen, c, (px + 1, py + 1, max(1, cell - 2), max(1, cell - 2)))


def decode_features_by_block(data: bytes, base: int, origins):
    """Decode feature banks and map them directly into per-block and world cells.

    Bank layout:
    - +0x1F8 -> blocks 0..3
    - +0x278 -> blocks 4..7
    - +0x2F8 -> blocks 8..11
    """
    per_block = {b: [] for b in range(12)}
    world = []

    for bank_idx, off in enumerate(FEATURE_GRID_OFFSETS):
        grid = decode_feature_grid(data, base, off)
        for q in range(4):
            block = bank_idx * 4 + q
            if block >= 12 or not block_enabled(origins, block):
                continue
            qx = q % 2
            qy = q // 2
            bx, by = origins[block]
            for ly in range(8):
                gy = qy * 8 + ly
                for lx in range(8):
                    gx = qx * 8 + lx
                    v = grid[gy][gx]
                    if v == 0:
                        continue
                    per_block[block].append((lx, ly, v))
                    world.append((bx + lx, by + ly, v))

    return per_block, world


def resolve_world_cell(origins, wx, wy, prefer_block=None):
    if prefer_block is not None:
        ox, oy = origins[prefer_block]
        if ox <= wx <= ox + 7 and oy <= wy <= oy + 7:
            return prefer_block, wy - oy, wx - ox
    for b, (ox, oy) in enumerate(origins):
        if ox <= wx <= ox + 7 and oy <= wy <= oy + 7:
            return b, wy - oy, wx - ox
    return None


def wall_mode_value(a_vals, b_vals, origins, base, block, row, col, mode):
    # mode 0/1: local south/east.
    if mode == 0:
        return a_vals[block][row][col]
    if mode == 1:
        return b_vals[block][row][col]

    # mode 2/3: cross-block north/west via world resolver.
    ox, oy = origins[block]
    wx = ox + col
    wy = oy + row
    if mode == 2:
        res = resolve_world_cell(origins, wx, wy - 1, prefer_block=block)
    else:
        res = resolve_world_cell(origins, wx - 1, wy, prefer_block=block)

    # Out-of-bounds semantics for this record: open (0) when opted in, else blocked (2).
    if res is None:
        return 0 if base in OOB_OPEN_BASES else 2

    rb, rr, rc = res
    return a_vals[rb][rr][rc] if mode == 2 else b_vals[rb][rr][rc]


def build_mode_boundaries(a_vals, b_vals, origins, base, block):
    h = [[False] * 8 for _ in range(9)]
    v = [[False] * 9 for _ in range(8)]
    for y in range(9):
        for x in range(8):
            if y == 0:
                h[y][x] = wall_mode_value(a_vals, b_vals, origins, base, block, 0, x, 2) != 0
            else:
                h[y][x] = wall_mode_value(a_vals, b_vals, origins, base, block, y - 1, x, 0) != 0
    for y in range(8):
        for x in range(9):
            if x == 0:
                v[y][x] = wall_mode_value(a_vals, b_vals, origins, base, block, y, 0, 3) != 0
            else:
                v[y][x] = wall_mode_value(a_vals, b_vals, origins, base, block, y, x - 1, 1) != 0
    return h, v


def draw_block_panel(screen, ox, oy, cell, boundaries, color, width):
    h, v = boundaries
    for i in range(9):
        x = ox + i * cell
        y = oy + i * cell
        pygame.draw.line(screen, (56, 56, 62), (x, oy), (x, oy + 8 * cell), 1)
        pygame.draw.line(screen, (56, 56, 62), (ox, y), (ox + 8 * cell, y), 1)

    for y in range(9):
        yy = oy + y * cell
        for x in range(8):
            if h[y][x]:
                x0 = ox + x * cell
                pygame.draw.line(screen, color, (x0, yy), (x0 + cell, yy), width)
    for y in range(8):
        y0 = oy + y * cell
        for x in range(9):
            if v[y][x]:
                xx = ox + x * cell
                pygame.draw.line(screen, color, (xx, y0), (xx, y0 + cell), width)


def block_enabled(origins, b):
    x, y = origins[b]
    return not (x == 0 and y == 0)


def stitched_bounds(origins):
    xs = [x for x, _ in origins]
    ys = [y for _, y in origins]
    return min(xs), min(ys), max(xs) + 8, max(ys) + 8


def draw_stitched(screen, ox, oy, cell, boundaries_by_block, origins, color, width, flip_x=False, flip_y=False):
    min_x, min_y, max_x, max_y = stitched_bounds(origins)
    surf_w = max(1, (max_x - min_x) * cell)
    surf_h = max(1, (max_y - min_y) * cell)
    tmp = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

    for b in range(12):
        if b not in boundaries_by_block:
            continue
        if not block_enabled(origins, b):
            continue
        bx, by = origins[b]
        px = (bx - min_x) * cell
        py = (by - min_y) * cell
        draw_block_panel(tmp, px, py, cell, boundaries_by_block[b], color, width)

    if flip_x or flip_y:
        tmp = pygame.transform.flip(tmp, flip_x, flip_y)
    screen.blit(tmp, (ox, oy))


def collect_world_edges(boundaries_by_block, origins):
    out = set()
    for b in range(12):
        if b not in boundaries_by_block:
            continue
        if not block_enabled(origins, b):
            continue
        ox, oy = origins[b]
        h, v = boundaries_by_block[b]
        for y in range(9):
            for x in range(8):
                if h[y][x]:
                    out.add(("h", ox + x, oy + y))
        for y in range(8):
            for x in range(9):
                if v[y][x]:
                    out.add(("v", ox + x, oy + y))
    return out


def draw_world_edges(screen, ox, oy, cell, edges, origins, color, width, flip_x=False, flip_y=False):
    min_x, min_y, max_x, max_y = stitched_bounds(origins)
    surf_w = max(1, (max_x - min_x) * cell)
    surf_h = max(1, (max_y - min_y) * cell)
    tmp = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

    for kind, x, y in edges:
        px = (x - min_x) * cell
        py = (y - min_y) * cell
        if kind == "h":
            pygame.draw.line(tmp, color, (px, py), (px + cell, py), width)
        else:
            pygame.draw.line(tmp, color, (px, py), (px, py + cell), width)

    if flip_x or flip_y:
        tmp = pygame.transform.flip(tmp, flip_x, flip_y)
    screen.blit(tmp, (ox, oy))


def collect_world_edge_values(a_vals, b_vals, origins, base):
    out = []
    for b, (ox, oy) in enumerate(origins):
        if not block_enabled(origins, b):
            continue
        for y in range(9):
            for x in range(8):
                if y == 0:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, 0, x, 2)
                else:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y - 1, x, 0)
                if val:
                    out.append(("h", ox + x, oy + y, val))
        for y in range(8):
            for x in range(9):
                if x == 0:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y, 0, 3)
                else:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y, x - 1, 1)
                if val:
                    out.append(("v", ox + x, oy + y, val))
    return out


def collect_block_edge_values(a_vals, b_vals, origins, base):
    out = {b: [] for b in range(12)}
    for b, _ in enumerate(origins):
        if not block_enabled(origins, b):
            continue
        for y in range(9):
            for x in range(8):
                if y == 0:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, 0, x, 2)
                else:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y - 1, x, 0)
                if val:
                    out[b].append(("h", x, y, val))
        for y in range(8):
            for x in range(9):
                if x == 0:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y, 0, 3)
                else:
                    val = wall_mode_value(a_vals, b_vals, origins, base, b, y, x - 1, 1)
                if val:
                    out[b].append(("v", x, y, val))
    return out


def draw_edge_markers(
    screen,
    ox,
    oy,
    cell,
    edge_vals,
    origins,
    color,
    radius=2,
    value_filter=(1, 3),
    flip_x=False,
    flip_y=False,
    shape="circle",
):
    min_x, min_y, max_x, max_y = stitched_bounds(origins)
    surf_w = max(1, (max_x - min_x) * cell)
    surf_h = max(1, (max_y - min_y) * cell)
    tmp = pygame.Surface((surf_w, surf_h), pygame.SRCALPHA)

    for kind, x, y, val in edge_vals:
        if val not in value_filter:
            continue
        px = (x - min_x) * cell
        py = (y - min_y) * cell
        if kind == "h":
            cx, cy = px + (cell // 2), py
        else:
            cx, cy = px, py + (cell // 2)
        if shape == "square":
            d = radius * 2
            pygame.draw.rect(tmp, color, (cx - radius, cy - radius, d, d))
        else:
            pygame.draw.circle(tmp, color, (cx, cy), radius)

    if flip_x or flip_y:
        tmp = pygame.transform.flip(tmp, flip_x, flip_y)
    screen.blit(tmp, (ox, oy))


def draw_block_edge_markers(screen, ox, oy, cell, block_edge_vals, color, radius=3, value_filter=(1,), shape="square"):
    for kind, x, y, val in block_edge_vals:
        if val not in value_filter:
            continue
        px = ox + x * cell
        py = oy + y * cell
        if kind == "h":
            cx, cy = px + (cell // 2), py
        else:
            cx, cy = px, py + (cell // 2)
        if shape == "square":
            d = radius * 2
            pygame.draw.rect(screen, color, (cx - radius, cy - radius, d, d))
        else:
            pygame.draw.circle(screen, color, (cx, cy), radius)


def main():
    ap = argparse.ArgumentParser(description="Render Wizardry 7 map records from SCENARIO.DBS")
    ap.add_argument(
        "--map-id",
        type=lambda s: int(s, 0),
        default=0,
        help=f"Index into CONFIRMED_BASES (0..{len(CONFIRMED_BASES) - 1}, default 0)",
    )
    ap.add_argument(
        "--dbs",
        type=Path,
        default=DBS_PATH,
        help=f"Path to SCENARIO.DBS (default {DBS_PATH})",
    )
    ap.add_argument(
        "--list-bases",
        action="store_true",
        help="Print confirmed base offsets and exit",
    )
    args = ap.parse_args()

    max_maps = len(CONFIRMED_BASES)

    if args.list_bases:
        for i, b in enumerate(CONFIRMED_BASES):
            print(f"[{i:2d}] base=0x{b:06X}")
        return

    data = load(args.dbs)

    def decode_for(map_index: int):
        base = record_base(map_index)
        if base + MAP_RECORD_SIZE > len(data):
            raise ValueError(
                f"map index {map_index} base 0x{base:X} + 0x{MAP_RECORD_SIZE:X} outside {args.dbs.name}"
            )
        if base + MAX_FEATURE_END > len(data):
            raise ValueError(
                f"map index {map_index} feature bank +0x{FEATURE_GRID_OFFSETS[-1]:X} past end of {args.dbs.name}"
            )
        a_vals, b_vals = decode_wall_planes(data, base)
        origins = decode_origins(data, base)
        feature_by_block, world_features = decode_features_by_block(data, base, origins)
        bounds = {}
        for b in range(12):
            bounds[b] = build_mode_boundaries(a_vals, b_vals, origins, base, b)
        edge_vals = collect_world_edge_values(a_vals, b_vals, origins, base)
        block_edge_vals = collect_block_edge_values(a_vals, b_vals, origins, base)
        return (
            base,
            origins,
            bounds,
            edge_vals,
            block_edge_vals,
            feature_by_block,
            world_features,
        )

    map_id = max(0, min(args.map_id, max_maps - 1))
    (
        base,
        origins,
        bounds,
        edge_vals,
        block_edge_vals,
        feature_by_block,
        world_features,
    ) = decode_for(map_id)

    pygame.init()
    screen = pygame.display.set_mode((1700, 980))
    pygame.display.set_caption("Wizardry 7 Map Records (SCENARIO.DBS)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 17)

    panel_cell = 14
    gap = 12
    p_w = 8 * panel_cell
    p_h = 8 * panel_cell
    atlas_x = 24
    atlas_y = 90

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_RIGHT:
                map_id = (map_id + 1) % max_maps
                (
                    base,
                    origins,
                    bounds,
                    edge_vals,
                    block_edge_vals,
                    feature_by_block,
                    world_features,
                ) = decode_for(map_id)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_LEFT:
                map_id = (map_id - 1) % max_maps
                (
                    base,
                    origins,
                    bounds,
                    edge_vals,
                    block_edge_vals,
                    feature_by_block,
                    world_features,
                ) = decode_for(map_id)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                name = f"wiz7_map{map_id:02d}_base{base:06X}.png"
                pygame.image.save(screen, name)

        screen.fill((20, 20, 24))

        # 4x3 block atlas.
        for b in range(12):
            gx = b % 4
            gy = b // 4
            px = atlas_x + gx * (p_w + gap)
            py = atlas_y + gy * (p_h + gap)
            pygame.draw.rect(screen, (84, 84, 92), (px, py, p_w, p_h), 1)
            lab = f"B{b} ({origins[b][0]},{origins[b][1]})"
            screen.blit(font.render(lab, True, (180, 180, 190)), (px, py - 18))
            draw_block_features(screen, px, py, panel_cell, feature_by_block.get(b, []))
            draw_block_panel(screen, px, py, panel_cell, bounds[b], (230, 235, 245), 2)
            draw_block_edge_markers(
                screen,
                px,
                py,
                panel_cell,
                block_edge_vals.get(b, []),
                (170, 120, 60),
                radius=3,
                value_filter=(3,),
                shape="circle",
            )
            draw_block_edge_markers(
                screen,
                px,
                py,
                panel_cell,
                block_edge_vals.get(b, []),
                (80, 180, 220),
                radius=3,
                value_filter=(1,),
                shape="square",
            )

        # Stitched composite.
        stitched_cell = 8
        min_x, min_y, max_x, max_y = stitched_bounds(origins)
        stitched_w = max(1, (max_x - min_x) * stitched_cell)
        stitched_h = max(1, (max_y - min_y) * stitched_cell)
        desired_x = atlas_x + 4 * (p_w + gap) + 24
        max_x_fit = screen.get_width() - stitched_w - 20
        st_x = max(20, min(desired_x, max_x_fit))
        st_y = atlas_y
        max_y_fit = screen.get_height() - stitched_h - 20
        st_y = max(20, min(st_y, max_y_fit))
        draw_stitched(
            screen, st_x, st_y, stitched_cell, bounds, origins, (230, 235, 245), 2, flip_y=True
        )
        # Value semantics (current best RE model):
        # - 1: passage-like special edge
        # - 3: door-like special edge
        draw_edge_markers(
            screen,
            st_x,
            st_y,
            stitched_cell,
            edge_vals,
            origins,
            (170, 120, 60),
            radius=3,
            value_filter=(3,),
            flip_y=True,
            shape="circle",
        )
        draw_edge_markers(
            screen,
            st_x,
            st_y,
            stitched_cell,
            edge_vals,
            origins,
            (80, 180, 220),
            radius=3,
            value_filter=(1,),
            flip_y=True,
            shape="square",
        )
        draw_world_features(screen, st_x, st_y, stitched_cell, world_features, origins, flip_y=True)

        lines = [
            f"Map {map_id} (base 0x{base:06X} in SCENARIO.DBS)  [{map_id + 1}/{max_maps}]  stride table not uniform",
            "Walls: mode-resolved 2-bit planes (+0x60/+0x120), stitched by +0x1E0/+0x1EC origin tables",
            "Features: banks +0x1F8 (B0-3), +0x278 (B4-7), +0x2F8 (B8-11) as 16x16 4-bit grids",
            "White=walls, Brown circles=doors(v=3), Cyan squares=passages(v=1), Filled cells=map features",
            f"Left/Right=prev/next confirmed record (0..{max_maps - 1}), S=save PNG, Esc=quit",
        ]
        for i, t in enumerate(lines):
            screen.blit(font.render(t, True, (220, 220, 225)), (24, 20 + i * 18))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
