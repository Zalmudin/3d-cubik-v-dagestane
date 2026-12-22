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
