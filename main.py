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
