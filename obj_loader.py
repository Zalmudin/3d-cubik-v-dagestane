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
