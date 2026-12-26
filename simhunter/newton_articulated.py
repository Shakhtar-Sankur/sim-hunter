"""Newton (NVIDIA, Google DeepMind and Disney Research) against the independent jointed-robot reference.

Newton stores velocities in its own coordinates (free joints: velocity of the centre of mass, world axes; ball joints:
parent-side axes). `transform` builds the exact change of coordinates, so every number is compared in Newton's own units.
Newton computes in 32-bit floats: the allowed difference grows with the conditioning of each robot's mass matrix.
"""
import sys, json, collections, warnings
import numpy as np, warp as wp
wp.config.quiet = True
import newton
from simhunter.articulated import *
from simhunter.articulated import _below
import inspect
STEP = inspect.signature(newton.solvers.SolverFeatherstone.step).parameters
warnings.filterwarnings('ignore')
SKEW = False      # True re-finds newton-physics/newton#5562: two hinges on one body that are not at right angles
skew = lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def simple(seed, stage=0):
    """Stage 0: at most one joint per body, no springs or dampers. 1: with springs, dampers and reference angles.
    2: several joints per body in the form Newton can represent exactly (slides first, one common hinge point)."""
    r = random_robot(seed, passive=stage > 0, motors=False); q, v, f = [], [], []; at = {(i, k): (iq, iv) for i, k, _, iq, iv in dofs(r)}
    for i, b in enumerate(r['bodies']):
        b['gravcomp'] = 0.; order = list(range(len(b['joints'])))
        if stage < 2: order = order[:1]
        elif any(b['joints'][k]['type'] == 'ball' for k in order): order = [k for k in order if b['joints'][k]['type'] == 'ball']
        else: order.sort(key=lambda k: b['joints'][k]['type'] == 'hinge')
        for k in order:
            j = b['joints'][k]; iq, iv = at[i, k]; n = {'free': (7, 6), 'ball': (4, 3)}.get(j['type'], (1, 1)); q += [*r['q'][iq:iq+n[0]]]; v += [*r['v'][iv:iv+n[1]]]; f += [*r['f'][iv:iv+n[1]]]
            if j['type'] != 'free':
                j['pos'] = b['joints'][order[0]]['pos']
                if stage == 0: j['ref'] = 0.
        b['joints'] = [b['joints'][k] for k in order]
        hinges = [j for j in b['joints'] if j['type'] == 'hinge']            # newton#5562 (known): two hinges must be at right angles
        if len(hinges) > 1 and not SKEW:
            for n, j in enumerate(hinges):
                for h in hinges[:n]: j['axis'] = j['axis'] - (j['axis'] @ h['axis']) * h['axis']
                j['axis'] = j['axis'] / np.linalg.norm(j['axis'])
    r.update(q=np.array(q), v=np.array(v), f=np.array(f)); return r


def transform(r, ref):
    """Newton velocity = T @ (reference velocity); drift = dT/dt @ (reference velocity)."""
    n = len(r['v']); T = np.eye(n); drift = np.zeros(n)
    for i, _, j, iq, iv in dofs(r):
        b = ref.B[i]; P = ref.B[b['parent']] if b['parent'] >= 0 else None
        if j['type'] == 'free':
            d = b['c'] - b['o']; T[iv:iv+3, iv+3:iv+6] = -skew(d) @ b['R']; T[iv+3:iv+6, iv+3:iv+6] = b['R']; drift[iv:iv+3] = np.cross(b['w'], np.cross(b['w'], d))
        elif j['type'] == 'ball': T[iv:iv+3, iv:iv+3] = quat_mat(r['q'][iq:iq+4])
    return T, drift


def build(r):
    b = newton.ModelBuilder(); b.add_mjcf(robot_xml(r), parse_sites=False, parse_mujoco_options=False); m = b.finalize(device='cpu')
    m.set_gravity(tuple(float(x) for x in r['gravity'])); label = [str(s).split('/')[-1] for s in m.body_label]; return m, [label.index(f'b{i}') for i in range(len(r['bodies']))]


def index(m, r, body):
    """Newton coordinate and velocity positions of every reference joint."""
    child = m.joint_child.numpy().tolist(); qs, vs = m.joint_q_start.numpy(), m.joint_qd_start.numpy(); Q, V = [], []; used = collections.Counter()
    for i, _, j, _, _ in dofs(r):
        k = child.index(body[i]); nq, nv = {'free': (7, 6), 'ball': (4, 3)}.get(j['type'], (1, 1)); o = used[i]; used[i] += 1; Q += range(qs[k]+o, qs[k]+o+nq); V += range(vs[k]+o, vs[k]+o+nv)
    assert len(set(V)) == len(V) == m.joint_dof_count; return np.array(Q, int), np.array(V, int)


def newton_q(r):
    q = r['q'].copy()
    for _, _, j, iq, _ in dofs(r):
        if j['type'] in ('hinge', 'slide'): q[iq] -= j['ref']
        o = {'free': iq+3, 'ball': iq}.get(j['type'])
        if o is not None: q[o:o+4] = np.roll(q[o:o+4], -1)
    return q


def M_noarm(r, ref, Ti): return Ti.T @ (ref.M() - np.diag(armature(r, ref.nv))) @ Ti


def wrenches(r, s):
    """Force and torque each inbound joint transmits to its body's subtree, about that body's centre of mass, world axes."""
    out = []
    for i, b in enumerate(s.B):
        F, T = np.zeros(3), np.zeros(3)
        for j, c in enumerate(s.B):
            if _below(s.B, j, i): f = c['m']*(c['ac'] - r['gravity']) - r['x'][j, :3]; F += f; T += c['I']@c['al'] + np.cross(c['w'], c['I']@c['w']) - r['x'][j, 3:] + np.cross(c['c']-b['c'], f)
        out.append([*F, *T])
    return np.array(out)


def engines(r, m, body, V, s0, s1, c, v, T, Ti, drift, want, M, tol, put, h=.004):
    """Steel: symplectic Euler with joint damping folded into the mass matrix, as documented. Two step sizes are combined so that the error of the step itself cancels to first order."""
    out, exact = [], []; D = np.zeros(len(want))
    for _, _, j, _, iv in dofs(r):
        if j['type'] != 'free': D[iv:iv+(3 if j['type'] == 'ball' else 1)] = j['damping']
    for dt in (h, h/2):
        e = np.linalg.solve(M + dt*np.diag(D), M @ want); exact.append((e, wrenches(r, Reference(r, vdot=Ti @ (e - drift)))))
        sol = newton.solvers.SolverSteel(m); sol._default_angular_damping.zero_()        # documented default: 0.05/s on free bodies
        ob = sol.observables(['body_parent_f']); sol.step(s0, s1, c, None, dt, observables=ob); out.append(((s1.joint_qd.numpy()[V].astype(float) - v[V]) / dt, ob.body_parent_f.numpy()[body].astype(float)))
    a, f = (2*y - x for x, y in zip(*out)); want, W = (2*y - x for x, y in zip(*exact)); noise = 1e-6 * np.abs(v).max() / h; top = max(1., np.abs(want).max()); size = max(1., np.abs(W).max())
    put('Steel acceleration', np.abs(a - want).max() / top, 10*tol + 2e-3 + noise / top); put('Steel joint reaction', np.abs(f - W).max() / size, 10*tol + 2e-3)


def check(seed, stage=0):
    r = simple(seed, stage)
    if not len(r['v']): return {}
    m, body = build(r); Q, V = index(m, r, body); ref = Reference(r); T, drift = transform(r, ref); Ti = np.linalg.inv(T); res = {}
    M = Ti.T @ ref.M() @ Ti; acc = exact_acc(r); tol = 1e-4 + 2e-6 * np.linalg.cond(M / np.sqrt(np.outer(np.diag(M), np.diag(M))))
    put = lambda k, e, t: res.__setitem__(k, e / t)
    s0, s1, c = m.state(), m.state(), m.control(); q = np.zeros(m.joint_coord_count, np.float32); v = np.zeros(m.joint_dof_count, np.float32); f = v.copy()
    q[Q], v[V], f[V] = newton_q(r), T @ r['v'], Ti.T @ r['f']; s0.joint_q.assign(q); s0.joint_qd.assign(v); c.joint_f.assign(f); newton.eval_fk(m, s0.joint_q, s0.joint_qd, s0)
    bq, bv = s0.body_q.numpy()[body], s0.body_qd.numpy()[body]
    put('body position', max(np.abs(bq[i, :3] - b['o']).max() for i, b in enumerate(ref.B)), 1e-5)
    put('body rotation', max(np.abs(quat_mat(np.roll(bq[i, 3:], 1)) - b['R']).max() for i, b in enumerate(ref.B)), 1e-5)
    put('body velocity', max(rel(bv[i], [*b['vc'], *b['w']], 1.) for i, b in enumerate(ref.B)), 2e-5)
    H = newton.eval_mass_matrix(m, s0).numpy(); art = m.joint_articulation.numpy(); starts = m.articulation_start.numpy(); vs = m.joint_qd_start.numpy(); full = np.zeros((len(v), len(v)))
    for a in range(m.articulation_count): x, y = vs[starts[a]], vs[starts[a+1]]; full[x:y, x:y] = H[a][:y-x, :y-x]
    put('mass matrix', rel(full[np.ix_(V, V)], M), 1e-5)
    x = np.zeros((m.body_count, 6), np.float32); x[body] = r['x']; s0.body_f.assign(x); want = T @ acc + drift
    full_g, full_c = wp.zeros(m.joint_dof_count, dtype=float, device='cpu'), wp.zeros(m.joint_dof_count, dtype=float, device='cpu'); newton.eval_inverse_dynamics_passive(m, s0, gravity_force=full_g, coriolis_force=full_c)
    still = Reference(r, v=0*r['v']); g = Ti.T @ still.bias(); cor = Ti.T @ (ref.bias(gravity=False)) - M_noarm(r, ref, Ti) @ drift; big = max(1., np.abs(g).max(), np.abs(cor).max())
    put('gravity force', np.abs(full_g.numpy()[V] - g).max() / big, 2e-5); put('Coriolis force', np.abs(full_c.numpy()[V] - cor).max() / big, 2e-5)
    sol = newton.solvers.SolverFeatherstone(m, angular_damping=0.); ob = sol.observables(['body_parent_f']); sol.step(s0, s1, c, None, 1.0, observables=ob) if 'observables' in STEP else sol.step(s0, s1, c, None, 1.0)
    put('Featherstone acceleration', rel(s1.joint_qd.numpy()[V] - v[V], want), tol)
    full_ref = Reference(r, vdot=-Ti @ drift); pf = ob.body_parent_f.numpy()[body]; W = wrenches(r, full_ref); size = max(1., np.abs(W).max()); floating = any(j['type'] == 'free' for b in r['bodies'] for j in b['joints'])
    if not floating: put('Featherstone joint reaction', np.abs(pf - W).max() / size, tol)      # documented: at zero joint acceleration, a diagnostic only for floating bases
    engines(r, m, body, V, s0, s1, c, v, T, Ti, drift, want, M, tol, put)
    ms = newton.solvers.SolverMuJoCo(m, integrator='euler', disable_contacts=True); ms.step(s0, s1, c, None, 1e-3); mj = ms.mj_model; name = [mj.body(k).name.split('/')[-1] for k in range(mj.nbody)]; D = []; used = collections.Counter()
    for i, _, j, _, _ in dofs(r):
        k = [x for x, nm in enumerate(name) if nm.split('_')[0] == f'b{i}' or nm.endswith(f'b{i}')][0]; n = {'free': 6, 'ball': 3}.get(j['type'], 1); a = mj.body_dofadr[k] + used[i]; used[i] += n; D += range(a, a+n)
    put('MuJoCo engine acceleration', rel(ms.mjw_data.qacc.numpy()[0][D], acc), tol)
    return res


if __name__ == '__main__':
    a, b, st = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0; W = collections.defaultdict(lambda: (0, None)); bad = collections.defaultdict(list); n = 0; skipped = collections.Counter()
    for seed in range(a, b):
        try: out = check(seed, st)
        except Exception as e: skipped[type(e).__name__ + ': ' + str(e)[:140]] += 1; continue
        for k, v in out.items():
            n += 1
            if not v <= 1: bad[k].append(seed)
            if not v <= W[k][0]: W[k] = (float(v), seed)
    print(json.dumps(dict(checks=n, worst=dict(W), bad={k: (len(v), v[:8]) for k, v in bad.items()}, skipped=skipped), indent=0))
