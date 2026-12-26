"""Sim Hunter for MuJoCo: random scenes, transformations that must not change the physics, and a chaos-aware test.

For each scene and transformation the final world positions of all bodies are mapped back to the original frame and
compared with the original run. Contact-rich scenes are chaotic, so the comparison is made against the scene's own
sensitivity: the same scene with every initial position nudged by 1e-12 m. A result is flagged only when the
transformation changes the outcome far more than that nudge does (ratio > 1000) and by more than 1e-9 m.

The convex collider is iterative (ccd_tolerance, default 1e-6), so contact depths are only accurate to that
tolerance and depend on rounding; hunts run with ccd_tolerance 1e-12 and 1000 iterations so findings reflect the
physics, not the documented tolerance.

Pyramidal friction cones are built in a contact frame whose tangent directions depend on the world orientation
(documented approximation), so rotation results with cone="pyramidal" are recorded as 'expected' rather than flagged.
"""
import json, sys, time
import numpy as np
import mujoco

from .scenes import random_scene, to_xml, quat_to_mat

NUDGE = 1e-12
RATIO = 1e3
FLOOR = 1e-9


def run(scene, frame_pos=(0, 0, 0), frame_quat=(1, 0, 0, 0), order=None, nudge=0.0, momentum=False):
    m = mujoco.MjModel.from_xml_string(to_xml(scene, frame_pos, frame_quat, order))
    d = mujoco.MjData(m)
    R = quat_to_mat(np.array(frame_quat, float))
    for b in scene['bodies']:
        j = m.body(b['name']).jntadr[0]
        qv = m.jnt_dofadr[j]
        d.qvel[qv:qv + 3] = R @ np.array(b['v'])         # linear velocity: world frame
        d.qvel[qv + 3:qv + 6] = b['w']                   # angular velocity: body frame
        if nudge:                                        # a different random direction for every body
            qa = m.jnt_qposadr[j]
            r = np.random.default_rng([scene['seed'], int(b['name'][1:])]).normal(size=3)
            d.qpos[qa:qa + 3] += nudge * r / np.linalg.norm(r)
    mujoco.mj_forward(m, d)
    p0 = total_momentum(m, d)
    for _ in range(scene['steps']):
        mujoco.mj_step(m, d)
    pos = {b['name']: (R.T @ (d.xpos[m.body(b['name']).id] - np.array(frame_pos, float))) for b in scene['bodies']}
    finite = bool(np.all(np.isfinite(d.qpos)))
    if momentum:
        return pos, finite, int(d.ncon), (p0, total_momentum(m, d))
    return pos, finite, int(d.ncon)


def total_momentum(m, d):
    """Sum of m * v over free bodies (free-joint linear velocity is the body origin's world velocity; the origin is
    placed at the centre of mass because each body has one geom centred on it)."""
    p = np.zeros(3)
    for b in range(1, m.nbody):
        j = m.body_jntadr[b]; qv = m.jnt_dofadr[j]
        p += m.body_mass[b] * d.qvel[qv:qv + 3]
    return p


def gap(a, b):
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in a)


def random_rotation(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def hunt(seed):
    s = random_scene(seed)
    rng = np.random.default_rng(seed + 99)
    base, fin, ncon = run(s)
    nudged, _, _ = run(s, nudge=NUDGE)
    chaos = gap(base, nudged)
    tests = {'translate': dict(frame_pos=tuple(rng.uniform(-50, 50, 3))),
             'rotate': dict(frame_quat=tuple(random_rotation(rng))),
             'reorder': dict(order=list(rng.permutation(len(s['bodies']))))}
    out = dict(seed=seed, kind=s['kind'], n=len(s['bodies']), contact=s['contact'], ground=s['ground'], integrator=s['integrator'],
               cone=s['cone'], solver=s['solver'], condim=s['condim'], steps=s['steps'], finite=fin, ncon_end=ncon, chaos=chaos, results={})
    if s['kind'] == 'cloud':                                   # zero gravity, no ground: momentum must be conserved
        _, _, _, (p0, p1) = run(s, momentum=True)
        scale = sum(abs(np.array(b['v'])).sum() for b in s['bodies']) + 1e-12
        drift = float(np.max(np.abs(p1 - p0)))
        out['results']['momentum'] = dict(gap=drift, label='flag' if drift > 1e-9 * max(1.0, float(np.max(np.abs(p0))) + 1) else 'ok')
    for name, kw in tests.items():
        res, f2, _ = run(s, **kw)
        g = gap(base, res)
        bad = (g > max(RATIO * chaos, FLOOR)) or (f2 != fin)
        label = 'ok'
        if bad:
            label = 'expected' if (name == 'rotate' and s['cone'] == 'pyramidal' and s['contact']) else 'flag'
        out['results'][name] = dict(gap=g, label=label)
    return out


if __name__ == '__main__':
    a, b, outf = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    with open(outf, 'a') as fo:
        for seed in range(a, b):
            t = time.time()
            try: r = hunt(seed)
            except Exception as e: r = dict(seed=seed, error=str(e)[:300])
            r['sec'] = round(time.time() - t, 2)
            if 'error' in r or any(v['label'] == 'flag' for v in r['results'].values()):
                r['scene'] = random_scene(seed)
                print(json.dumps(r)[:400], flush=True)
            fo.write(json.dumps(r) + '\n'); fo.flush()
