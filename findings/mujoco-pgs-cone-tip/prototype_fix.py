"""Prototype remedy for the PGS cone-tip problem, checked on contact states from random scenes.

pgs() re-implements the block update of MuJoCo's PGS for elliptic cones (step along the ray from the cone tip, then
friction with the normal fixed). With tip=True one case is added: at zero force, if |mu * r_t| > r_n the tip is not
optimal, so step along the cone ray (1, -mu^2 r_t / |mu r_t|) first. Results are compared with Newton on states where
Newton and CG agree. Run from the repository root: python findings/mujoco-pgs-cone-tip/prototype_fix.py
"""
import sys, os, collections
from multiprocessing import Pool
import numpy as np, mujoco
sys.path.insert(0, os.getcwd())
from simhunter import scenes
def build(s, solver=None, tol=None, it=None, **kw):
    s = dict(s); 
    if solver: s['solver'] = solver
    m = mujoco.MjModel.from_xml_string(scenes.to_xml(s, **kw)); d = mujoco.MjData(m)
    if tol is not None: m.opt.tolerance = tol
    if it: m.opt.iterations = it
    for b in s['bodies']:
        j = m.body(b['name']).jntadr[0]; q = m.jnt_dofadr[j]; d.qvel[q:q+3] = b['v']; d.qvel[q+3:q+6] = b['w']
    return m, d
def dual(m, d):
    """dual cost 1/2 f'(A+R)f + f'b from efc quantities, computed independently with dense J, M"""
    nv, ne = m.nv, d.nefc
    J = np.zeros((ne, nv)); 
    I = np.eye(nv); 
    if mujoco.mj_isSparse(m):
        J = np.zeros((ne, nv)); mujoco.mju_sparse2dense(J, d.efc_J.ravel(), d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind.ravel())
    else: J = d.efc_J.reshape(ne, nv).copy()
    M = np.zeros((nv, nv))
    for i in range(nv):
        r = np.zeros(nv); mujoco.mj_mulM(m, d, r, I[i]); M[i] = r
    A = J @ np.linalg.solve(M, J.T); R = np.diag(d.efc_R); b = J @ d.qacc_smooth - d.efc_aref
    f = d.efc_force.copy()
    return A + R, b, f
C = collections.Counter()
def friction(A, c, mu, n):                      # min 1/2 x'Ax + c'x  s.t. |x/mu| <= n
    x = np.linalg.solve(A, -c)
    if np.linalg.norm(x/mu) <= n: return x
    S = np.diag(mu); As = S@A@S; cs = S@c; lo, hi = 0., np.linalg.norm(cs)/n + 1
    for _ in range(100):
        l = .5*(lo+hi); y = np.linalg.solve(As + l*np.eye(len(c)), -cs)
        if np.linalg.norm(y) > n: lo = l
        else: hi = l
    return S@y*(n/max(np.linalg.norm(y),1e-300))
def pgs(H, b, blocks, tip, sweeps=3000):
    f = np.zeros(len(b))
    for it in range(sweeps):
        old = f.copy()
        for ix, mu in blocks:
            A = H[np.ix_(ix, ix)]; res = b[ix] + H[ix]@f; x = f[ix].copy(); o = x.copy()
            if x[0] < 1e-15:
                x[:] = 0; r = res - A@o
                gt = np.linalg.norm(mu*r[1:])
                if tip and gt > r[0] and gt > 0:   # the tip is optimal only if |mu*r_t| <= r_n; else step along the best cone ray
                    v = np.r_[1., -mu*mu*r[1:]/gt]; x = max(0., -(v@r)/(v@A@v))*v
                else: x[0] = max(0., -r[0]/A[0, 0])
            else:
                den = x@A@x
                if den > 1e-15: x = x + max(-1., -(x@res)/den)*x
            if x[0] < 1e-15: x[:] = 0
            else: x[1:] = friction(A[1:, 1:], res[1:] - A[1:, 1:]@o[1:] + A[1:, 0]*(x[0]-o[0]), mu, x[0])
            f[ix] = x
        if np.abs(f-old).max() <= 1e-13*(1+np.abs(f).max()): break
    return f
def check(s, step, tag, every=None):
    m, d = build(s, 'Newton', 1e-14, 500); mp, dp = build(s, 'PGS', 1e-14, 5000); mc, dc = build(s, 'CG', 1e-14, 5000)
    for k in range(step+1):
        mujoco.mj_forward(m, d)
        if d.ncon and (k == step if every is None else k % every == 0):
            for a, e in ((mp, dp), (mc, dc)): e.qpos[:] = d.qpos; e.qvel[:] = d.qvel; e.qacc_warmstart[:] = 0; mujoco.mj_forward(a, e)
            H, b, fN = dual(m, d); sc = np.abs(fN).max()+1e-9
            if np.abs(dc.efc_force-fN).max()/sc < 1e-5:
                bl = []; ok = True
                for c in range(d.ncon):
                    K = d.contact[c]; i = K.efc_address
                    if i < 0: continue
                    bl.append((np.arange(i, i+K.dim), K.friction[:K.dim-1].copy()))
                if sum(len(x[0]) for x in bl) == len(b):
                    e0, e1, eM = (np.abs(x-fN).max()/sc for x in (pgs(H,b,bl,False), pgs(H,b,bl,True), dp.efc_force))
                    stuck = any(dp.efc_force[ix[0]] < 1e-12 and np.linalg.norm(mu*(b+H@dp.efc_force)[ix[1:]]) > (b+H@dp.efc_force)[ix[0]]*(1+1e-6)+1e-9 for ix, mu in bl)
                    C[tag,'states'] += 1; C[tag,'MuJoCo PGS wrong'] += eM > 1e-3; C[tag,'  of those: a contact trapped at the tip'] += eM > 1e-3 and stuck
                    C[tag,'my copy of PGS wrong'] += e0 > 1e-3; C[tag,'my copy + tip step wrong'] += e1 > 1e-3
                    if every is None: print(tag, f'force error: MuJoCo PGS {eM:.2e}, copy {e0:.2e}, copy+tip step {e1:.2e}, trapped at tip: {stuck}')
        mujoco.mj_Euler(m, d)


def chunk(seeds):
    C.clear()
    for seed in seeds:
        s = scenes.random_scene(seed)
        if s['contact']:
            s['integrator'] = 'Euler'; s['cone'] = 'elliptic'; check(s, min(s['steps'], 200) - 1, 'random', every=10)
    return dict(C)


if __name__ == '__main__':
    total = collections.Counter()
    with Pool(4) as p:
        for r in p.imap_unordered(chunk, [range(40000 + k, 40160, 16) for k in range(16)]): total.update(r)
    for k in ('states', 'MuJoCo PGS wrong', '  of those: a contact trapped at the tip', 'my copy of PGS wrong', 'my copy + tip step wrong'):
        print(f'{k:42s} {total["random", k]}')
