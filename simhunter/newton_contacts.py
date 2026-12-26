"""Contacts in every Newton engine against exact textbook answers. The plane is level and gravity is tilted by an angle.

box:    slides with g (sin t - mu cos t), or stays when tan t <= mu.
sphere: rolls with 5/7 g sin t when mu >= 2/7 tan t, otherwise slides with g (sin t - mu cos t) and spins up with 5/2 mu g cos t / R.
"""
import sys, json, warnings
import numpy as np, warp as wp
wp.config.quiet = True
import newton
warnings.filterwarnings('ignore')
S = newton.solvers; G = 9.81
K = lambda kind: (lambda m: S.SolverKamino(m, config=S.SolverKamino.Config(dynamics_solver=kind)))
ENGINES = {'MuJoCo': lambda m: S.SolverMuJoCo(m, use_mujoco_contacts=False, iterations=100, ls_iterations=50, cone='elliptic', impratio=100.), 'Kamino padmm': K('padmm'), 'Kamino scc': K('scc'), 'Kamino lox': K('lox'),
           'Steel': lambda m: S.SolverSteel(m, iterations=50), 'XPBD': lambda m: S.SolverXPBD(m, iterations=20, rigid_contact_con_weighting=False)}


def run(engine, shape, mu, deg, h=1e-3, n=600):
    t = np.deg2rad(deg); b = newton.ModelBuilder(gravity=(G*np.sin(t), 0., -G*np.cos(t))); D = newton.ModelBuilder.ShapeConfig; c = D(mu=mu, density=1000., mu_torsional=0., mu_rolling=0., restitution=0.)
    b.add_ground_plane(cfg=c); k = b.add_body(xform=wp.transform((0, 0, .1), wp.quat_identity()))
    b.add_shape_box(k, hx=.2, hy=.2, hz=.1, cfg=c) if shape == 'box' else b.add_shape_sphere(k, radius=.1, cfg=c)
    m = b.finalize(device='cpu'); sol = ENGINES[engine](m); s0, s1, ctl = m.state(), m.state(), m.control(); newton.eval_fk(m, s0.joint_q, s0.joint_qd, s0); pipe = newton.CollisionPipeline(m); con = pipe.contacts(); V = []
    for _ in range(n):
        s0.clear_forces(); pipe.collide(s0, con); sol.step(s0, s1, ctl, con, h); s0, s1 = s1, s0; V.append(s0.body_qd.numpy()[0].copy())
    V = np.array(V); j = n // 3; T = (n - 1 - j) * h
    return (V[-1] - V[j]) / T, V[-1], s0.body_q.numpy()[0]


def exact(shape, mu, deg):
    t = np.deg2rad(deg); slide = G * (np.sin(t) - mu*np.cos(t))
    if shape == 'box': return max(0., slide), 0.
    return (5/7*G*np.sin(t), 5/7*G*np.sin(t)/.1) if mu >= 2/7*np.tan(t) else (slide, 2.5*mu*G*np.cos(t)/.1)


if __name__ == '__main__':
    for e in sys.argv[1].split(','):
        for shape, mu, deg in (('box', .5, 20), ('box', .3, 30), ('box', 0., 15), ('sphere', .5, 20), ('sphere', .1, 40), ('sphere', 0., 15)):
            try:
                a, v, q = run(e, shape, mu, deg); ax, wy = exact(shape, mu, deg); print(f'{e:13s}{shape:7s} mu {mu:.1f} slope {deg:2d}  a = {a[0]:7.3f} (exact {ax:6.3f})  spin-up = {a[4]:8.3f} (exact {wy:7.3f})  height {q[2]:.4f}', flush=True)
            except Exception as x: print(e, shape, type(x).__name__, str(x)[:200], flush=True); break
