import math
import os

GRID_MIN, GRID_MAX, GRID_STEP = -32.0, 32.0, 2.0
WATER_Y = 0.55
LAKE_CX, LAKE_CZ = 6.5, -5.0
LAKE_R = 5.0
LAKE_SEG = 24

HEIGHT_GRASS_MAX = 3.0
HEIGHT_ROCK_MAX = 6.5


def smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


# рельеф
def terrain_height(x: float, z: float) -> float:
    r = math.hypot(x, z)

    n = math.sin(0.31 * x + 0.9) * math.cos(0.27 * z + 0.4)
    n += 0.55 * math.sin(0.53 * x + 1.7) * math.cos(0.49 * z + 2.1)
    n += 0.35 * abs(math.sin(0.41 * z + 0.6)) * abs(math.cos(0.37 * x + 1.3))
    n = max(0.0, min(1.0, (n + 1.9) / 3.8))

    m = smoothstep(9.0, 16.0, r)
    h = 1.0 + m * 11.0 * (n ** 1.4)

    dl = math.hypot(x - LAKE_CX, z - LAKE_CZ)
    h -= 2.4 * math.exp(-(dl / 3.2) ** 2)
    return h


def material_by_height(avg_y: float) -> str:
    if avg_y < HEIGHT_GRASS_MAX:
        return "grass"
    if avg_y < HEIGHT_ROCK_MAX:
        return "rock"
    return "snow"


def main() -> None:
    n = int(round((GRID_MAX - GRID_MIN) / GRID_STEP))
    verts = []
    grid_idx = [[0] * (n + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        for j in range(n + 1):
            x = GRID_MIN + i * GRID_STEP
            z = GRID_MIN + j * GRID_STEP
            verts.append((x, terrain_height(x, z), z))
            grid_idx[i][j] = len(verts)

    faces = {"grass": [], "rock": [], "snow": []}
    for i in range(n):
        for j in range(n):
            a = grid_idx[i][j]
            b = grid_idx[i + 1][j]
            c = grid_idx[i + 1][j + 1]
            d = grid_idx[i][j + 1]
            tri = [(a, c, b), (a, d, c)]
            for f in tri:
                ys = [verts[k - 1][1] for k in f]
                faces[material_by_height(sum(ys) / 3.0)].append(f)

    center = len(verts) + 1
    verts.append((LAKE_CX, WATER_Y, LAKE_CZ))
    ring = []
    for k in range(LAKE_SEG):
        ang = 2.0 * math.pi * k / LAKE_SEG
        verts.append((LAKE_CX + LAKE_R * math.cos(ang), WATER_Y,
                      LAKE_CZ + LAKE_R * math.sin(ang)))
        ring.append(len(verts))
    water_faces = []
    for k in range(LAKE_SEG):
        water_faces.append((center, ring[(k + 1) % LAKE_SEG], ring[k]))

    lines = [
        "o mountains",
        "",
    ]
    lines += ["v  %8.3f  %8.3f  %8.3f" % v for v in verts]
    lines.append("")
    lines.append("g terrain")
    for mat in ("grass", "rock", "snow"):
        if not faces[mat]:
            continue
        lines.append("usemtl %s" % mat)
        lines += ["f  %d  %d  %d" % f for f in faces[mat]]
    lines.append("")
    lines.append("g water")
    lines.append("usemtl water")
    lines += ["f  %d  %d  %d" % f for f in water_faces]

    out_path = os.path.join(os.path.dirname(__file__), "mountains.obj")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    n_tris = sum(len(v) for v in faces.values()) + len(water_faces)
    print("OK: %s" % os.path.normpath(out_path))
    print("вершин: %d, треугольников: %d" % (len(verts), n_tris))
    print("материалы: grass=%d, rock=%d, snow=%d, water=%d" % (
        len(faces["grass"]), len(faces["rock"]), len(faces["snow"]), len(water_faces)))


if __name__ == "__main__":
    main()
