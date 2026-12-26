"""Random MuJoCo scenes and the transformations that must not change their physics.

A scene is a plain dict (so it can be saved, reduced and replayed) that renders to MJCF. Every transformation is
applied to the scene description itself, never to the simulator, so the simulator sees an ordinary model:

  translate   wrap all bodies and the ground in a <frame> moved by a vector
  rotate      wrap them in a rotated <frame> and rotate gravity and the initial linear velocities with it
  reorder     list the bodies in a different order (results compared by body name)

Initial velocities are set after compiling: free-joint linear velocity is in the world frame and is rotated; angular
velocity is in the body frame and is not.
"""
import numpy as np

GEOMS = ('sphere', 'box', 'capsule', 'ellipsoid', 'cylinder')
INTEGRATORS = ('Euler', 'implicit', 'implicitfast', 'RK4')


def random_scene(seed):
    """Three kinds of scene: 'free' (bodies scattered, optional gravity and ground), 'stack' (bodies dropped close
    together onto the ground, so contacts last) and 'cloud' (zero gravity, no ground, bodies thrown at each other:
    total linear momentum must be conserved exactly)."""
    rng = np.random.default_rng(seed)
    kind = str(rng.choice(['free', 'stack', 'cloud'], p=[0.3, 0.45, 0.25]))
    n = int(rng.integers(1, 6)) if kind == 'free' else int(rng.integers(2, 7))
    if kind == 'free':
        contact = bool(rng.random() < 0.7)
        gravity = bool(rng.random() < 0.8) if contact else bool(rng.random() < 0.5)
    else:
        contact, gravity = True, kind == 'stack'
    ground = contact and gravity
    spread = {'free': 0.6, 'stack': 0.12, 'cloud': 0.25}[kind]
    bodies = []
    for i in range(n):
        g = str(rng.choice(GEOMS))
        size = rng.uniform(0.03, 0.15, 3).round(4).tolist()
        z = 0.1 + 0.35 * i + rng.uniform(0, 0.1) if kind != 'cloud' else rng.uniform(-spread, spread)
        if kind == 'stack': z = 0.16 + 0.31 * i
        pos = [round(float(rng.uniform(-spread, spread)), 4), round(float(rng.uniform(-spread, spread)), 4), round(float(z), 4)]
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        bodies.append(dict(name=f'b{i}', geom=g, size=size, pos=pos, quat=q.round(6).tolist(),
                           density=round(float(rng.uniform(300, 3000)), 1),
                           v=(rng.normal(0, 0.5, 3) if kind != 'cloud' else -np.array(pos) * rng.uniform(1, 4)).round(4).tolist(),
                           w=rng.normal(0, 3 if kind != 'stack' else 0.5, 3).round(4).tolist(),
                           friction=round(float(rng.uniform(0.2, 1.2)), 3)))
    return dict(seed=seed, kind=kind, bodies=bodies, ground=ground, gravity=9.81 if gravity else 0.0, contact=contact,
                integrator=str(rng.choice(INTEGRATORS)), timestep=float(rng.choice([0.001, 0.002, 0.005])),
                cone=str(rng.choice(['pyramidal', 'elliptic'])), solver=str(rng.choice(['Newton', 'CG', 'PGS'])),
                condim=int(rng.choice([1, 3, 4, 6])), steps=int(rng.choice([100, 200, 400])))


def _geom_xml(b, condim=3):
    s = b['size']
    size = {'sphere': s[:1], 'box': s, 'capsule': s[:2], 'ellipsoid': s, 'cylinder': s[:2]}[b['geom']]
    return (f'<geom type="{b["geom"]}" size="{" ".join(map(str, size))}" density="{b["density"]}" '
            f'friction="{b["friction"]} 0.005 0.0001" condim="{condim}"/>')


def to_xml(scene, frame_pos=(0, 0, 0), frame_quat=(1, 0, 0, 0), order=None):
    R = quat_to_mat(np.array(frame_quat, float))
    g = R @ np.array([0, 0, -scene['gravity']])
    flags = '' if scene['contact'] else '<flag contact="disable"/>'
    bodies = scene['bodies'] if order is None else [scene['bodies'][k] for k in order]
    body_xml = ''.join(
        f'<body name="{b["name"]}" pos="{" ".join(map(str, b["pos"]))}" quat="{" ".join(map(str, b["quat"]))}">'
        f'<freejoint/>{_geom_xml(b, scene.get("condim", 3))}</body>' for b in bodies)
    ground = '<geom name="ground" type="plane" size="0 0 1" friction="1 0.005 0.0001"/>' if scene['ground'] else ''
    return (f'<mujoco><option ccd_tolerance="1e-12" ccd_iterations="1000" timestep="{scene["timestep"]}" integrator="{scene["integrator"]}" cone="{scene["cone"]}" solver="{scene.get("solver", "Newton")}" '
            f'gravity="{float(g[0])!r} {float(g[1])!r} {float(g[2])!r}">{flags}</option><worldbody>'
            f'<frame pos="{" ".join(map(repr, map(float, frame_pos)))}" quat="{" ".join(map(repr, map(float, frame_quat)))}">'
            f'{ground}{body_xml}</frame></worldbody></mujoco>')


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
