"""Random jointed robots checked against an independent derivation of rigid-body dynamics.

The reference below is written from Newton-Euler mechanics and the documented MJCF conventions. It reads only the random
description the XML is built from, never a MuJoCo result, so agreement is evidence about both.
"""
import numpy as np

G0 = np.array([0, 0, -9.81])


# ---------- small rotation helpers ----------
def quat_mat(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def axis_mat(s, a):
    K = np.array([[0, -s[2], s[1]], [s[2], 0, -s[0]], [-s[1], s[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def unit(rng, n=3):
    v = rng.normal(size=n)
    return v / np.linalg.norm(v)


# ---------- random robot ----------
def depth_first(bodies):
    """MJCF numbers bodies in document order: each branch is finished before the next one starts."""
    order = []

    def visit(p): [(order.append(i), visit(i)) for i, b in enumerate(bodies) if b['parent'] == p]
    visit(-1); new = {old: k for k, old in enumerate(order)}; new[-1] = -1
    return [dict(bodies[i], parent=new[bodies[i]['parent']]) for i in order]


def random_robot(seed, passive=True, motors=True):
    rng = np.random.default_rng(seed); nb = int(rng.integers(2, 8)); bodies = []; floating = rng.random() < 0.4
    for i in range(nb):
        parent = -1 if i == 0 or rng.random() < 0.1 else int(rng.integers(0, i))
        a = 10 ** rng.uniform(-3, -1, 3); I = np.array([a[1]+a[2], a[0]+a[2], a[0]+a[1]])      # a sum of squares: always physical
        b = dict(parent=parent, pos=rng.uniform(-.4, .4, 3), quat=unit(rng, 4), mass=10 ** rng.uniform(-1.3, .7),
                 ipos=rng.uniform(-.15, .15, 3), iquat=unit(rng, 4), inertia=I, joints=[], gravcomp=float(rng.choice([0, 0, 0, 1, .5])))
        if parent == -1 and floating and i == 0: b['joints'].append(dict(type='free'))
        else:
            for _ in range(int(rng.choice([0, 1, 1, 1, 2, 3])) if i else 1):
                t = str(rng.choice(['hinge', 'hinge', 'slide', 'ball']))
                if t == 'ball' and b['joints']: t = 'hinge'
                j = dict(type=t, pos=rng.uniform(-.2, .2, 3), axis=unit(rng), armature=0., damping=0., stiffness=0., ref=0., springref=0.)
                if rng.random() < .3: j['armature'] = 10 ** rng.uniform(-3, -1)
                if passive and rng.random() < .4: j['damping'] = 10 ** rng.uniform(-2, .5)
                if passive and t != 'ball' and rng.random() < .4: j['stiffness'] = 10 ** rng.uniform(-1, 1.5); j['springref'] = rng.uniform(-.5, .5)
                if t != 'ball' and rng.random() < .3: j['ref'] = rng.uniform(-.5, .5)
                b['joints'].append(j)
                if t == 'ball': break
        b['site'] = dict(pos=rng.uniform(-.2, .2, 3), quat=unit(rng, 4))
        bodies.append(b)
    bodies = depth_first(bodies)
    r = dict(seed=seed, bodies=bodies, gravity=G0 if rng.random() < .8 else rng.uniform(-9, 9, 3), motors=[])
    q, v = [], []
    for b in bodies:
        for j in b['joints']:
            if j['type'] == 'free': q += [*rng.uniform(-1, 1, 3), *unit(rng, 4)]; v += [*rng.normal(size=6)]
            elif j['type'] == 'ball': q += [*unit(rng, 4)]; v += [*(2*rng.normal(size=3))]
            else: q.append(rng.uniform(-2, 2)*(1 if j['type'] == 'hinge' else .3)); v.append(2*rng.normal())
    r['q'], r['v'] = np.array(q, float), np.array(v, float); nv = len(v)
    r['f'] = rng.normal(size=nv) * (rng.random() < .7); r['x'] = rng.normal(size=(nb, 6)) * (rng.random() < .5)
    if motors:
        for i, b in enumerate(bodies):
            for k, j in enumerate(b['joints']):
                if j['type'] in ('hinge', 'slide') and rng.random() < .5:
                    kind = str(rng.choice(['motor', 'position', 'velocity']))
                    r['motors'].append(dict(kind=kind, joint=(i, k), gear=float(rng.uniform(-3, 3)), kp=float(10**rng.uniform(-1, 1.5)), kv=float(10**rng.uniform(-2, .5)), ctrl=float(rng.normal())))
    return r


def robot_xml(r, integrator='Euler', timestep=1e-3, extra_option=''):
    f = lambda a: ' '.join(repr(float(x)) for x in np.atleast_1d(a)); kids = {i: [] for i in range(-1, len(r['bodies']))}
    for i, b in enumerate(r['bodies']): kids[b['parent']].append(i)

    def body(i):
        b = r['bodies'][i]; s = f'<body name="b{i}" pos="{f(b["pos"])}" quat="{f(b["quat"])}" gravcomp="{b["gravcomp"]!r}">'
        for k, j in enumerate(b['joints']):
            if j['type'] == 'free': s += f'<freejoint name="j{i}_{k}"/>'; continue
            s += f'<joint name="j{i}_{k}" type="{j["type"]}" pos="{f(j["pos"])}" armature="{f(j["armature"])}" damping="{f(j["damping"])}"'
            if j['type'] != 'ball': s += f' axis="{f(j["axis"])}" stiffness="{f(j["stiffness"])}" ref="{f(j["ref"])}" springref="{f(j["springref"])}"'
            s += '/>'
        s += f'<inertial pos="{f(b["ipos"])}" quat="{f(b["iquat"])}" mass="{f(b["mass"])}" diaginertia="{f(b["inertia"])}"/>'
        s += f'<site name="s{i}" pos="{f(b["site"]["pos"])}" quat="{f(b["site"]["quat"])}"/>'
        return s + ''.join(body(c) for c in kids[i]) + '</body>'
    act = ''
    for m in r['motors']:
        i, k = m['joint']; g = f'joint="j{i}_{k}" gear="{m["gear"]!r}"'
        act += f'<motor {g}/>' if m['kind'] == 'motor' else f'<position {g} kp="{m["kp"]!r}" kv="{m["kv"]!r}"/>' if m['kind'] == 'position' else f'<velocity {g} kv="{m["kv"]!r}"/>'
    sen = ''.join(f'<accelerometer site="s{i}"/><gyro site="s{i}"/><velocimeter site="s{i}"/><force site="s{i}"/><torque site="s{i}"/><framelinacc objtype="site" objname="s{i}"/><frameangacc objtype="site" objname="s{i}"/>'
                  f'<subtreelinvel body="b{i}"/><subtreeangmom body="b{i}"/>' for i in range(len(r['bodies'])))
    return (f'<mujoco><compiler angle="radian" autolimits="true" boundmass="0" balanceinertia="false"/><option timestep="{timestep!r}" integrator="{integrator}" gravity="{f(r["gravity"])}" {extra_option}>'
            f'<flag energy="enable"/></option><worldbody>{"".join(body(i) for i in kids[-1])}</worldbody><actuator>{act}</actuator><sensor>{sen}</sensor></mujoco>')


# ---------- independent dynamics ----------
class Reference:
    """Kinematics, velocity products and accelerations of every body for given q, v, vdot."""

    def __init__(s, r, q=None, v=None, vdot=None):
        q = r['q'] if q is None else q; v = r['v'] if v is None else v; nv = len(v); vdot = np.zeros(nv) if vdot is None else vdot
        s.r, s.v, s.nv, s.B = r, v, nv, []; iq = iv = 0; X = np.cross
        for i, b in enumerate(r['bodies']):
            P = s.B[b['parent']] if b['parent'] >= 0 else None
            if P is None: R, o, w, al, vo, ao, cols = np.eye(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), []
            else: R, o, w, al, vo, ao, cols = P['R'], P['o'], P['w'], P['al'], P['vo'], P['ao'], list(P['cols'])

            def shift(o, vo, ao, p, w, al): d = p - o; return p, vo + X(w, d), ao + X(al, d) + X(w, X(w, d))
            o, vo, ao = shift(o, vo, ao, o + R @ b['pos'], w, al); R = R @ quat_mat(b['quat']); b_iv = iv
            for j in b['joints']:
                if j['type'] == 'free':
                    o = q[iq:iq+3].copy(); R = quat_mat(q[iq+3:iq+7]); vo, ao = v[iv:iv+3].copy(), vdot[iv:iv+3].copy(); w, al = R @ v[iv+3:iv+6], R @ vdot[iv+3:iv+6]
                    cols = [(iv+k, 'slide', np.eye(3)[k], None) for k in range(3)] + [(iv+3+k, 'hinge', R[:, k], ('body', i)) for k in range(3)]; fr = o; cols = [(d, t, a, fr if t == 'hinge' else None) for d, t, a, _ in cols]
                    iq += 7; iv += 6; continue
                p = o + R @ j['pos']
                if j['type'] == 'slide':
                    a = R @ j['axis']; o = o + a * (q[iq] - j['ref']); vo, ao = _coincident(vo, ao, w, al, a * (q[iq] - j['ref'])); vo, ao = vo + a*v[iv], ao + a*vdot[iv] + 2*X(w, a*v[iv])
                    cols = cols + [(iv, 'slide', a, None)]; iq += 1; iv += 1; continue
                o2, vo, ao = shift(o, vo, ao, p, w, al)
                if j['type'] == 'hinge':
                    a = R @ j['axis']; R = R @ axis_mat(j['axis'], q[iq] - j['ref']); al = al + a*vdot[iv] + X(w, a*v[iv]); w = w + a*v[iv]; cols = cols + [(iv, 'hinge', a, p)]; iq += 1; iv += 1
                else:
                    R = R @ quat_mat(q[iq:iq+4]); wr = R @ v[iv:iv+3]; al = al + R @ vdot[iv:iv+3] + X(w, wr); w = w + wr; cols = cols + [(iv+k, 'hinge', R[:, k], p) for k in range(3)]; iq += 4; iv += 3
                o, vo, ao = shift(p, vo, ao, p - R @ j['pos'], w, al)
            Ri = R @ quat_mat(b['iquat']); c, vc, ac = shift(o, vo, ao, o + R @ b['ipos'], w, al)
            s.B.append(dict(R=R, o=o, w=w, al=al, vo=vo, ao=ao, cols=cols, c=c, vc=vc, ac=ac, I=Ri @ np.diag(b['inertia']) @ Ri.T, m=b['mass'], parent=b['parent']))

    def jac(s, b, p):
        Jv, Jw = np.zeros((3, s.nv)), np.zeros((3, s.nv))
        for d, t, a, anchor in b['cols']:
            if t == 'slide': Jv[:, d] = a
            else: Jw[:, d] = a; Jv[:, d] = np.cross(a, p - anchor)
        return Jv, Jw

    def M(s):
        M = np.diag(armature(s.r, s.nv))
        for b in s.B: Jv, Jw = s.jac(b, b['c']); M = M + b['m'] * Jv.T @ Jv + Jw.T @ b['I'] @ Jw
        return M

    def bias(s, gravity=True):
        """Generalised force needed for the current vdot, without armature."""
        t = np.zeros(s.nv)
        for b in s.B: Jv, Jw = s.jac(b, b['c']); t += Jv.T @ (b['m'] * (b['ac'] - s.r['gravity'] * gravity)) + Jw.T @ (b['I'] @ b['al'] + np.cross(b['w'], b['I'] @ b['w']))
        return t

    def external(s):
        t = np.zeros(s.nv)
        for i, b in enumerate(s.B): Jv, Jw = s.jac(b, b['c']); t += Jv.T @ (s.r['x'][i, :3] - s.r['bodies'][i]['gravcomp'] * b['m'] * s.r['gravity']) + Jw.T @ s.r['x'][i, 3:]
        return t

    def applied(s, x): return sum(s.jac(b, b['c'])[0].T @ x[i, :3] + s.jac(b, b['c'])[1].T @ x[i, 3:] for i, b in enumerate(s.B))

    def energy(s):
        kin = sum(.5*b['m']*b['vc']@b['vc'] + .5*b['w']@b['I']@b['w'] for b in s.B) + .5*(armature(s.r, s.nv)*s.v**2).sum()
        return -sum(b['m']*s.r['gravity']@b['c'] for b in s.B), kin


def _coincident(vo, ao, w, al, d): return vo + np.cross(w, d), ao + np.cross(al, d) + np.cross(w, np.cross(w, d))


def dofs(r):
    iq = iv = 0
    for i, b in enumerate(r['bodies']):
        for k, j in enumerate(b['joints']):
            yield i, k, j, iq, iv; n = {'free': (7, 6), 'ball': (4, 3)}.get(j['type'], (1, 1)); iq += n[0]; iv += n[1]


def armature(r, nv):
    a = np.zeros(nv)
    for _, _, j, _, iv in dofs(r):
        if j['type'] != 'free': a[iv:iv+(3 if j['type'] == 'ball' else 1)] = j['armature']
    return a


def joint_forces(r, q, v):
    """Springs, dampers and motors as generalised forces."""
    t = np.zeros(len(v)); at = {}
    for i, k, j, iq, iv in dofs(r):
        at[i, k] = (iq, iv)
        if j['type'] == 'free': continue
        n = 3 if j['type'] == 'ball' else 1; t[iv:iv+n] -= j['damping'] * v[iv:iv+n]
        if n == 1: t[iv] -= j['stiffness'] * (q[iq] - j['springref'])
    for m in r['motors']:
        iq, iv = at[m['joint']]; g = m['gear']; ref = r['bodies'][m['joint'][0]]['joints'][m['joint'][1]]['ref']
        L, Ld = g * q[iq], g * v[iv]
        F = m['ctrl'] if m['kind'] == 'motor' else m['kp']*(m['ctrl'] - L) - m['kv']*Ld if m['kind'] == 'position' else m['kv']*(m['ctrl'] - Ld)
        t[iv] += g * F
    return t


def motor_forces(r): return joint_forces(r, r['q'], r['v']) - joint_forces(dict(r, motors=[]), r['q'], r['v'])


def forces(r, q, v):
    s = Reference(r, q, v); return joint_forces(r, q, v) + r['f'] + s.external() - s.bias()


def exact_acc(r, q=None, v=None):
    q = r['q'] if q is None else q; v = r['v'] if v is None else v
    return np.linalg.solve(Reference(r, q, v).M(), forces(r, q, v))


def exact_sensors(r, acc):
    """Sensor values at every site, in MuJoCo's documented conventions, from the reference motion."""
    s = Reference(r, vdot=acc); out = []; n = len(s.B); X = np.cross; g = r['gravity']
    sub = [[j for j in range(n) if _below(s.B, j, i)] for i in range(n)]
    for i, b in enumerate(s.B):
        st = r['bodies'][i]['site']; p = b['o'] + b['R'] @ st['pos']; S = b['R'] @ quat_mat(st['quat']); d = p - b['o']
        vp = b['vo'] + X(b['w'], d); ap = b['ao'] + X(b['al'], d) + X(b['w'], X(b['w'], d))
        F, T = np.zeros(3), np.zeros(3)                       # force and torque the parent side exerts on this subtree, about the site
        for j in sub[i]:
            c = s.B[j]; f = c['m']*(c['ac'] - g*(1 - r['bodies'][j]['gravcomp'])) - r['x'][j, :3]; t = c['I']@c['al'] + X(c['w'], c['I']@c['w']) - r['x'][j, 3:]
            F += f; T += t + X(c['c'] - p, f)
        m = sum(s.B[j]['m'] for j in sub[i]); com = sum(s.B[j]['m']*s.B[j]['c'] for j in sub[i])/m; vcom = sum(s.B[j]['m']*s.B[j]['vc'] for j in sub[i])/m
        L = sum(s.B[j]['I']@s.B[j]['w'] + X(s.B[j]['c']-com, s.B[j]['m']*(s.B[j]['vc']-vcom)) for j in sub[i])
        out.append(dict(accelerometer=S.T@(ap-g), gyro=S.T@b['w'], velocimeter=S.T@vp, force=S.T@F, torque=S.T@T, framelinacc=ap-g, frameangacc=b['al'], subtreelinvel=vcom, subtreeangmom=L))
    return out


def _below(B, j, i):
    while j >= 0:
        if j == i: return True
        j = B[j]['parent']
    return False


SENSORS = ['accelerometer', 'gyro', 'velocimeter', 'force', 'torque', 'framelinacc', 'frameangacc', 'subtreelinvel', 'subtreeangmom']


def implicit_step(r, h, eps=1e-2):
    """One step of the documented implicit integrator: (M - h dF/dv) dv = h F, with F's velocity derivative by central differences."""
    q, v = r['q'], r['v']; nv = len(v); D = np.zeros((nv, nv))
    for k in range(nv):
        e = np.zeros(nv); e[k] = eps; D[:, k] = (forces(r, q, v+e) - forces(r, q, v-e)) / (2*eps)      # F is quadratic in v: central differences are exact up to rounding
    return v + np.linalg.solve(Reference(r).M() - h*D, h*forces(r, q, v))


# ---------- comparison ----------
def rel(a, b, floor=1e-3):
    a, b = np.asarray(a, float), np.asarray(b, float); return float(np.abs(a-b).max() / max(np.abs(a).max(), np.abs(b).max(), floor)) if a.size else 0.


def check(seed):
    import mujoco
    r = random_robot(seed); m = mujoco.MjModel.from_xml_string(robot_xml(r)); d = mujoco.MjData(m); res = {}
    if m.nv == 0: return res

    def load(m, d): d.qpos[:], d.qvel[:], d.qfrc_applied[:], d.xfrc_applied[1:], d.ctrl[:] = r['q'], r['v'], r['f'], r['x'], [a['ctrl'] for a in r['motors']]
    load(m, d); mujoco.mj_forward(m, d); ref = Reference(r); M = np.zeros((m.nv, m.nv))
    for k in range(m.nv): e = np.eye(m.nv)[k]; y = np.zeros(m.nv); mujoco.mj_mulM(m, d, y, e); M[k] = y
    acc = exact_acc(r); res['mass matrix'] = rel(M, ref.M()); res['bias force'] = rel(d.qfrc_bias, ref.bias()); res['acceleration'] = rel(d.qacc, acc)
    res['body positions'] = rel(d.xipos[1:], [b['c'] for b in ref.B])
    pot, kin = ref.energy(); spring = sum(.5*j['stiffness']*(r['q'][iq]-j['springref'])**2 for _, _, j, iq, _ in dofs(r) if j['type'] in ('hinge', 'slide'))
    res['kinetic energy'] = rel(d.energy[1], kin); res['potential energy'] = rel(d.energy[0], pot+spring)
    ex = exact_sensors(r, acc); plain = exact_sensors(dict(r, bodies=[dict(b, gravcomp=0.) for b in r['bodies']]), acc); k = 0
    for i in range(len(r['bodies'])):
        comp = any(r['bodies'][j]['gravcomp'] for j in range(len(ref.B)) if _below(ref.B, j, i))
        for name in SENSORS:
            # MuJoCo documents that gravity compensation is not yet collected by force and torque sensors: compare those sites
            # with the compensation force left out, and count them separately
            known = comp and name in ('force', 'torque'); key = f'sensor {name}' + (' (documented: ignores gravcomp)' if known else '')
            res[key] = max(res.get(key, 0), rel(d.sensordata[k:k+3], (plain if known else ex)[i][name])); k += 3
    mujoco.mj_inverse(m, d); res['inverse dynamics'] = rel(d.qfrc_inverse, r['f'] + ref.applied(r['x']) + motor_forces(r))
    for h in (1e-3, 2e-2):
        m2 = mujoco.MjModel.from_xml_string(robot_xml(r, 'implicit', h)); d2 = mujoco.MjData(m2); load(m2, d2); mujoco.mj_step(m2, d2); res[f'implicit step h={h}'] = rel(d2.qvel, implicit_step(r, h))
    return res


if __name__ == '__main__':
    import sys, json, collections
    a, b = int(sys.argv[1]), int(sys.argv[2]); W = collections.defaultdict(lambda: (0, None)); bad = collections.Counter(); n = 0
    for seed in range(a, b):
        for k, v in check(seed).items():
            n += 1; bad[k] += v > 1e-8
            if v > W[k][0]: W[k] = (v, seed)
    print(json.dumps(dict(checks=n, worst={k: W[k] for k in W}, bad=bad)))
