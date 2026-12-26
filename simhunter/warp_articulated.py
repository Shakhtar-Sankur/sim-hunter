"""MuJoCo Warp (NVIDIA / Google DeepMind) against the independent jointed-robot reference, one robot or a batch of worlds.

Warp computes in 32-bit floats, so the allowed difference grows with how sensitive each robot is: the condition number of
its mass matrix times the 32-bit rounding unit, with a wide margin. Only differences above that are flagged.
"""
import sys, json, collections, copy
import numpy as np, mujoco, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
from simhunter.articulated import *
from simhunter.articulated import _below

NW = 3


def states(r, seed):
    """The robot's own state and two others: same model, different motion and forces."""
    rng = np.random.default_rng(seed + 7); out = [r]
    for _ in range(NW - 1):
        s = copy.copy(r); q = r['q'].copy(); nb = len(r['bodies'])
        for _, _, j, iq, _ in dofs(r):
            if j['type'] == 'free': q[iq:iq+3] = rng.uniform(-1, 1, 3); q[iq+3:iq+7] = unit(rng, 4)
            elif j['type'] == 'ball': q[iq:iq+4] = unit(rng, 4)
            else: q[iq] = rng.uniform(-2, 2) * (1 if j['type'] == 'hinge' else .3)
        s.update(q=q, v=2*rng.normal(size=len(r['v'])), f=rng.normal(size=len(r['v'])), x=rng.normal(size=(nb, 6)), motors=[dict(a, ctrl=float(rng.normal())) for a in r['motors']]); out.append(s)
    return out


def load(m, r):
    d = mujoco.MjData(m); d.qpos[:], d.qvel[:], d.qfrc_applied[:], d.xfrc_applied[1:], d.ctrl[:] = r['q'], r['v'], r['f'], r['x'], [a['ctrl'] for a in r['motors']]; return d


def batch(m, ds):
    mw = mjw.put_model(m); dw = mjw.put_data(m, ds[0], nworld=len(ds))
    for name in ('qpos', 'qvel', 'qfrc_applied', 'xfrc_applied', 'ctrl'):
        a = getattr(dw, name); v = np.stack([getattr(d, name) for d in ds]).astype(np.float32)
        if v.size: a.assign(v.reshape(a.numpy().shape))
    return mw, dw


def check(seed):
    r = random_robot(seed); m = mujoco.MjModel.from_xml_string(robot_xml(r)); res = {}
    if m.nv == 0: return res
    rs = states(r, seed); ds = [load(m, s) for s in rs]; mw, dw = batch(m, ds); mjw.forward(mw, dw)
    qacc, sens, en = dw.qacc.numpy(), dw.sensordata.numpy(), dw.energy.numpy()

    def put(k, err, tol): res[k] = max(res.get(k, 0), err / tol)
    for w, s in enumerate(rs):
        ref = Reference(s); M = ref.M(); tol = 1e-4 + 2e-6 * np.linalg.cond(M / np.sqrt(np.outer(np.diag(M), np.diag(M)))); acc = exact_acc(s); tag = '' if w == 0 else ' (other worlds)'
        put('acceleration' + tag, rel(qacc[w], acc), tol); pot, kin = ref.energy(); spring = sum(.5*j['stiffness']*(s['q'][iq]-j['springref'])**2 for _, _, j, iq, _ in dofs(s) if j['type'] in ('hinge', 'slide'))
        put('energy' + tag, rel(en[w], [pot+spring, kin]), 1e-4)
        ex = exact_sensors(s, acc); plain = exact_sensors(dict(s, bodies=[dict(b, gravcomp=0.) for b in s['bodies']]), acc); k = 0; big = max(1., np.abs(acc).max())
        for i in range(len(s['bodies'])):
            comp = any(s['bodies'][j]['gravcomp'] for j in range(len(ref.B)) if _below(ref.B, j, i))
            for name in SENSORS:
                known = comp and name in ('force', 'torque'); want = (plain if known else ex)[i][name]
                put(f'sensor {name}' + tag, float(np.abs(sens[w][k:k+3] - want).max() / max(np.abs(want).max(), big if name not in ('gyro', 'velocimeter', 'subtreelinvel', 'subtreeangmom') else 1.)), tol); k += 3
    for integ in ('Euler', 'implicitfast', 'RK4'):
        mi = mujoco.MjModel.from_xml_string(robot_xml(r, integ, 5e-3)); di = [load(mi, s) for s in rs]; mw, dw = batch(mi, di); mjw.step(mw, dw); v, q = dw.qvel.numpy(), dw.qpos.numpy()
        for w, d in enumerate(di):
            mujoco.mj_step(mi, d); put(f'{integ} step velocity', rel(v[w], d.qvel), 1e-4 + tol*.1); put(f'{integ} step position', rel(q[w], d.qpos), 1e-4)
    return res


if __name__ == '__main__':
    a, b = int(sys.argv[1]), int(sys.argv[2]); W = collections.defaultdict(lambda: (0, None)); bad = collections.defaultdict(list); n = 0; skipped = collections.Counter()
    for seed in range(a, b):
        try: out = check(seed)
        except Exception as e: skipped[type(e).__name__ + ': ' + str(e)[:90]] += 1; continue
        for k, v in out.items():
            n += 1
            if v > 1: bad[k].append(seed)
            if not v <= W[k][0]: W[k] = (float(v), seed)
    print(json.dumps(dict(checks=n, worst=dict(W), bad=bad, skipped=skipped)))
