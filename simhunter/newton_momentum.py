"""Random bodies colliding in empty space: total linear and angular momentum cannot change, whatever the contact model."""
import sys, json
from simhunter.newton_contacts import *
from simhunter.articulated import quat_mat


def scene(seed):
    """Bodies aimed at the middle one, drawn again until none touch at the start."""
    for k in range(100):
        m, v, kinds = draw(np.random.default_rng([seed, k])); s = m.state(); p = newton.CollisionPipeline(m); c = p.contacts(); p.collide(s, c)
        if c.rigid_contact_count.numpy()[0] == 0: return m, v, kinds


def draw(rng):
    b = newton.ModelBuilder(gravity=(0, 0, 0)); n = int(rng.integers(2, 5)); D = newton.ModelBuilder.ShapeConfig; v = []; kinds = []
    for i in range(n):
        d = rng.normal(size=3); d /= np.linalg.norm(d); p = d * (rng.uniform(.3, .4) if i else 0.); q = rng.normal(size=4); q /= np.linalg.norm(q); k = b.add_body(xform=wp.transform(p, wp.quat(*q)))
        c = D(mu=float(rng.uniform(0, 1)), density=float(10**rng.uniform(2, 3.5)), mu_torsional=0., mu_rolling=0., restitution=0.); s = float(rng.uniform(.05, .1)); t = str(rng.choice(['sphere', 'box', 'capsule'])); kinds.append(t)
        off = wp.transform(rng.uniform(-.03, .03, 3), wp.quat_identity())
        if t == 'sphere': b.add_shape_sphere(k, xform=off, radius=s, cfg=c)
        elif t == 'box': b.add_shape_box(k, xform=off, hx=s, hy=.7*s, hz=.5*s, cfg=c)
        else: b.add_shape_capsule(k, xform=off, radius=.5*s, half_height=.6*s, cfg=c)
        v.append([*(-d * rng.uniform(.5, 1.5) * (i > 0) + .1*rng.normal(size=3)), *(2*rng.normal(size=3))])
    return b.finalize(device='cpu'), np.array(v, np.float32), kinds


def momentum(m, s):
    q, v = s.body_q.numpy().astype(float), s.body_qd.numpy().astype(float); M, I, C = m.body_mass.numpy(), m.body_inertia.numpy(), m.body_com.numpy(); P, L = np.zeros(3), np.zeros(3)
    for i in range(len(M)): R = quat_mat(np.roll(q[i, 3:], 1)); c = q[i, :3] + R @ C[i]; P += M[i]*v[i, :3]; L += np.cross(c, M[i]*v[i, :3]) + R @ I[i] @ R.T @ v[i, 3:]
    return P, L


def energy(m, s):
    q, v = s.body_q.numpy().astype(float), s.body_qd.numpy().astype(float); M, I = m.body_mass.numpy(), m.body_inertia.numpy()
    return sum(.5*M[i]*v[i, :3]@v[i, :3] + .5*v[i, 3:]@(R := quat_mat(np.roll(q[i, 3:], 1)))@I[i]@R.T@v[i, 3:] for i in range(len(M)))


def run(engine, seed, make=None, h=1e-3, T=.5):
    m, v, kinds = scene(seed); sol = (make or ENGINES[engine])(m)
    if engine == 'Steel': sol._default_angular_damping.zero_()
    s0, s1, ctl = m.state(), m.state(), m.control(); s0.joint_qd.assign(v.ravel()); newton.eval_fk(m, s0.joint_q, s0.joint_qd, s0); pipe = newton.CollisionPipeline(m); con = pipe.contacts(); P0, L0 = momentum(m, s0); hits = 0; M = m.body_mass.numpy()
    v0 = s0.body_qd.numpy().copy(); size = sum(M[i]*np.linalg.norm(v0[i, :3]) for i in range(len(M))); E0 = energy(m, s0); peak = E0; rise = 0.; E = E0
    for _ in range(int(T/h)):
        s0.clear_forces(); pipe.collide(s0, con); hits += int(con.rigid_contact_count.numpy()[0] > 0); sol.step(s0, s1, ctl, con, h); s0, s1 = s1, s0; e = energy(m, s0); rise = max(rise, e - E) if np.isfinite(e) else np.inf; E = e; peak = max(peak, e) if np.isfinite(e) else np.inf
    P, L = momentum(m, s0); return dict(engine=engine, seed=seed, h=h, kinds=kinds, hits=hits, dP=float(np.linalg.norm(P-P0)/size), dL=float(np.linalg.norm(L-L0)/(size*.2)), peak=float(peak/E0), end=float(E/E0))


if __name__ == '__main__':
    for e in sys.argv[1].split(','):
        for seed in range(int(sys.argv[2]), int(sys.argv[3])):
            try: o = run(e, seed); print(f"{e:13s}{seed:4d} steps in contact {o['hits']:4d}  momentum change {o['dP']:.2e}  spin change {o['dL']:.2e}  energy peak {o['peak']:.3f} end {o['end']:.3f}  {','.join(o['kinds'])}", flush=True)
            except Exception as x: print(e, seed, type(x).__name__, str(x)[:160], flush=True)
