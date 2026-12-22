![gif](scene.gif)

### main.py

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image

from matrices import model_matrix, scale, translation
from obj_loader import Mesh, load_obj
from renderer import render

ROOT = Path(__file__).resolve().parent


# солнце
def make_sun():
    verts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    tris = [(2, 4, 0), (2, 1, 4), (2, 5, 1), (2, 0, 5),
            (3, 0, 4), (3, 4, 1), (3, 1, 5), (3, 5, 0)]
    return Mesh(verts, tris, ["sun"] * len(tris))


def main():
    timeline = json.loads((ROOT / "timeline.json").read_text(encoding="utf-8"))
    meta = timeline["meta"]
    width, height = meta["resolution"]

    cube = load_obj(ROOT / "cube.obj")
    mountains = load_obj(ROOT / "mountains.obj")
    sun = make_sun()

    frames = []
    for state in timeline["frames"]:
        light_pos = np.array(state["light"]["position"])
        cube_matrix = model_matrix(state["cube"]["orientation_deg"],
                                   state["cube"]["center"],
                                   cube.center(), meta["cube_scale"])
        objects = [
            (mountains, np.eye(4), False),
            (cube, cube_matrix, False),
            (sun, translation(*light_pos) @ scale(0.8), True),
        ]
        pixels = render(objects, state["camera"], light_pos, width, height,
                        meta["fov_y_deg"], meta["near_plane"])
        frames.append(Image.fromarray(pixels))
        print(f"кадр {state['frame'] + 1}/{len(timeline['frames'])}")

    out = ROOT / "scene.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=1000 // meta["fps"], loop=0)
    print("Готово:", out)


if __name__ == "__main__":
    main()
```

### renderer.py

```python
import numpy as np

from matrices import transform, view_matrix

COLORS = {
    "grass": (98, 168, 88),
    "rock": (141, 117, 95),
    "snow": (238, 241, 245),
    "water": (58, 130, 186),
    "default": (206, 82, 46),
    "sun": (255, 214, 84),
}

SKY_TOP = np.array([84, 134, 194])
SKY_BOTTOM = np.array([212, 230, 238])

AMBIENT = 0.5
DIFFUSE = 0.75
FOG_START, FOG_END = 28.0, 80.0


# отсечение
def clip_near(points, near):
    result = []
    prev = points[-1]
    for cur in points:
        if (cur[2] >= near) != (prev[2] >= near):
            t = (near - prev[2]) / (cur[2] - prev[2])
            result.append(prev + t * (cur - prev))
        if cur[2] >= near:
            result.append(cur)
        prev = cur
    return result


# проекция
def project(point, fov, width, height):
    f = height / 2 / np.tan(np.radians(fov) / 2)
    x, y, z = point
    return np.array([width / 2 + f * x / z, height / 2 - f * y / z, z])


def draw_triangle(image, zbuffer, a, b, c, color):
    height, width = zbuffer.shape
    xs, ys = (a[0], b[0], c[0]), (a[1], b[1], c[1])

    x0, x1 = max(int(min(xs)), 0), min(int(max(xs)) + 1, width)
    y0, y1 = max(int(min(ys)), 0), min(int(max(ys)) + 1, height)
    if x0 >= x1 or y0 >= y1:
        return

    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if abs(area) < 1e-9:
        return

    px, py = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    wa = ((c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0])) / area
    wb = ((a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0])) / area
    wc = 1 - wa - wb
    inside = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9)

    # z-буфер
    inv_z = wa / a[2] + wb / b[2] + wc / c[2]
    depth = 1 / np.maximum(inv_z, 1e-9)

    zpart = zbuffer[y0:y1, x0:x1]
    visible = inside & (depth < zpart)
    zpart[visible] = depth[visible]
    image[y0:y1, x0:x1][visible] = color


def render(objects, camera, light_pos, width, height, fov, near):
    t = np.linspace(0, 1, height)[:, None]
    sky = SKY_TOP * (1 - t) + SKY_BOTTOM * t
    image = np.repeat(sky[:, None, :], width, axis=1)
    zbuffer = np.full((height, width), np.inf)

    view = view_matrix(camera["position"], camera["view_direction_deg"])
    eye = np.array(camera["position"])

    for mesh, model, glows in objects:
        world = transform(model, mesh.verts)
        cam = transform(view, world)

        for tri, material in zip(mesh.tris, mesh.materials):
            a, b, c = world[list(tri)]
            normal = np.cross(b - a, c - a)
            normal /= np.linalg.norm(normal)
            middle = (a + b + c) / 3

            # невидимые
            if normal @ (middle - eye) >= 0:
                continue

            color = np.array(COLORS[material], dtype=float)
            if not glows:
                # свет
                to_light = light_pos - middle
                to_light /= np.linalg.norm(to_light)
                light = AMBIENT + DIFFUSE * max(normal @ to_light, 0)
                color = np.minimum(color * light, 255)

                # туман
                depth = cam[list(tri), 2].mean()
                fog = np.clip((depth - FOG_START) / (FOG_END - FOG_START), 0, 1)
                color = color * (1 - fog) + SKY_BOTTOM * fog

            polygon = clip_near(list(cam[list(tri)]), near)
            if len(polygon) < 3:
                continue
            points = [project(p, fov, width, height) for p in polygon]
            for k in range(1, len(points) - 1):
                draw_triangle(image, zbuffer, points[0], points[k], points[k + 1], color)

    return image.astype(np.uint8)
```

### matrices.py

```python
import numpy as np


def translation(tx, ty, tz):
    m = np.eye(4)
    m[:3, 3] = (tx, ty, tz)
    return m


def scale(s):
    return np.diag([s, s, s, 1.0])


def rotation(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    m = np.eye(4)
    m[i, i], m[i, j] = c, -s
    m[j, i], m[j, j] = s, c
    return m


# модель
def model_matrix(angles, center, pivot, size):
    yaw, pitch, roll = angles
    return (translation(*center)
            @ rotation(1, yaw) @ rotation(0, pitch) @ rotation(2, roll)
            @ scale(size) @ translation(*-pivot))


# камера
def view_matrix(position, angles):
    yaw, pitch, roll = np.radians(angles)

    forward = np.array([np.cos(pitch) * np.sin(yaw),
                        np.sin(pitch),
                        np.cos(pitch) * np.cos(yaw)])
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # крен
    c, s = np.cos(roll), np.sin(roll)
    right, up = right * c + up * s, up * c - right * s

    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = right, up, forward
    m[:3, 3] = -m[:3, :3] @ np.asarray(position, dtype=float)
    return m


def transform(matrix, verts):
    return verts @ matrix[:3, :3].T + matrix[:3, 3]
```

### obj_loader.py

```python
import numpy as np


class Mesh:
    def __init__(self, verts, tris, materials):
        self.verts = np.array(verts, dtype=float)
        self.tris = tris
        self.materials = materials

    def center(self):
        return (self.verts.min(axis=0) + self.verts.max(axis=0)) / 2


def load_obj(path):
    verts, tris, materials = [], [], []
    material = "default"

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(x) for x in parts[1:4]])
            elif parts[0] == "usemtl":
                material = parts[1]
            elif parts[0] == "f":
                idx = [int(p.split("/")[0]) - 1 for p in parts[1:]]
                # триангуляция
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
                    materials.append(material)

    return Mesh(verts, tris, materials)
```

### generate_mountains.py

```python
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
```

### generate_timeline.py

```python
import json
from math import atan2, cos, degrees, hypot, pi, radians, sin
from pathlib import Path

N_FRAMES = 40
FPS = 10


def rounded(values):
    return [round(v, 3) for v in values]


# кадр
def frame(i):
    phase = 2 * pi * i / N_FRAMES

    center = (0, 2, 0)
    angles = (360 * i / N_FRAMES, 0, 0)

    radius = 14 + 0.7 * sin(phase)
    camera = (radius * cos(phase), 11 + 0.9 * sin(phase), radius * sin(phase))
    dx, dy, dz = -camera[0], 5 - camera[1], -camera[2]
    view = (degrees(atan2(dx, dz)), degrees(atan2(dy, hypot(dx, dz))), 0)

    azimuth = radians(290 + 15 * sin(phase))
    elevation = radians(21.5 + 2.5 * sin(phase + 1.3))
    light = (30 * cos(elevation) * cos(azimuth),
             30 * sin(elevation),
             30 * cos(elevation) * sin(azimuth))

    return {
        "frame": i,
        "time_s": i / FPS,
        "cube": {"center": rounded(center), "orientation_deg": rounded(angles)},
        "light": {"position": rounded(light)},
        "camera": {"position": rounded(camera), "view_direction_deg": rounded(view)},
    }


timeline = {
    "meta": {"fps": FPS, "resolution": [480, 360], "fov_y_deg": 55,
             "near_plane": 0.5, "cube_scale": 2},
    "frames": [frame(i) for i in range(N_FRAMES)],
}
path = Path(__file__).resolve().parent / "timeline.json"
path.write_text(json.dumps(timeline, indent=1), encoding="utf-8")
```
