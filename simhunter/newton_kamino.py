"""Newton's Kamino engine (maximal coordinates, constraint based) against the exact reference.

From rest, the acceleration over a very short step must equal the exact one: every velocity-dependent term is zero, and so
is the constraint error of a velocity-level method. Both solver back ends are checked, with joint reactions where offered.
"""
import sys, json, collections, warnings, copy
import simhunter.newton_articulated as N
from simhunter.newton_articulated import *
Kamino = newton.solvers.SolverKamino


def config(kind):
    c = Kamino.Config(dynamics_solver=kind); c.constraints = type(c.constraints)(alpha=0., beta=0., gamma=0.)
    if kind == 'padmm': c.padmm.max_iterations = 2000; c.padmm.primal_tolerance = c.padmm.dual_tolerance = 1e-7
    return c


def check(seed, stage=0, kinds=('padmm', 'scc'), h=1e-4):
    r = simple(seed, stage)
    if not len(r['v']): return {}
    r['v'] = 0 * r['v']
    for _, _, j, _, _ in dofs(r):
        if 'damping' in j: j['damping'] = j['stiffness'] = 0.       # Kamino: springs on ordinary joints are documented as unsupported
    m, body = build(r); Q, V = index(m, r, body); ref = Reference(r); T, _ = transform(r, ref); Ti = np.linalg.inv(T); M = ref.M(); acc = exact_acc(r); after = Reference(r, vdot=acc)
    q = np.zeros(m.joint_coord_count, np.float32); f = np.zeros(m.joint_dof_count, np.float32); q[Q] = newton_q(r); f[V] = Ti.T @ r['f']; x = np.zeros((m.body_count, 6), np.float32); x[body] = r['x']
    want = np.array([[*b['ac'], *b['al']] for b in after.B]); W = wrenches(r, after); res = {}; tol = 5e-3 + 2e-5 * np.linalg.cond(M / np.sqrt(np.outer(np.diag(M), np.diag(M))))
    for kind in kinds:
        s0, s1, c = m.state(), m.state(), m.control(); s0.joint_q.assign(q); c.joint_f.assign(f); newton.eval_fk(m, s0.joint_q, s0.joint_qd, s0); s0.body_f.assign(x)
        sol = Kamino(m, config=config(kind)); ob = sol.observables(['body_qdd', 'body_parent_f']); sol.step(s0, s1, c, None, h, observables=ob)
        a = ob.body_qdd.numpy()[body]; p = ob.body_parent_f.numpy()[body]
        free = [i for i, b in enumerate(r['bodies']) if b['parent'] < 0 and any(j['type'] == 'free' for j in b['joints'])]; keep = [i for i in range(len(body)) if i not in free]
        res[f'{kind} acceleration'] = np.abs(a - want).max() / max(1., np.abs(want).max()) / tol
        if keep: res[f'{kind} joint reaction'] = np.abs(p - W)[keep].max() / max(1., np.abs(W[keep]).max()) / tol
    return res


if __name__ == '__main__':
    a, b, st = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); W = collections.defaultdict(lambda: (0, None)); bad = collections.defaultdict(list); n = 0; skipped = collections.Counter()
    for seed in range(a, b):
        try: out = check(seed, st)
        except Exception as e: skipped[type(e).__name__ + ': ' + str(e)[:160]] += 1; continue
        for k, v in out.items():
            n += 1
            if not v <= 1: bad[k].append((seed, round(float(v), 1)))
            if not v <= W[k][0]: W[k] = (float(v), seed)
    print(json.dumps(dict(checks=n, worst=dict(W), bad={k: (len(v), v[:12]) for k, v in bad.items()}, skipped=skipped)))
