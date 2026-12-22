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
