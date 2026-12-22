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
