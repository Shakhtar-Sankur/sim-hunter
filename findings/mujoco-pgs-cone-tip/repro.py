"""MuJoCo PGS with elliptic cones: a contact whose force starts at zero can stay at zero when the solution is not zero.

One sphere on a floor, sliding at vx and separating at vz. The contact problem is diagonal here, so its solution can be
written down by hand. Newton and CG reproduce it; PGS returns zero force whenever the unconstrained normal force is
zero (b_n > 0) although sliding makes the solution non-zero, for any tolerance and iteration limit.

Run: python repro.py   (needs: pip install mujoco numpy)
"""
import numpy as np, mujoco

XML = """<mujoco><option timestep="0.002" cone="elliptic" solver="{s}" tolerance="0" iterations="1000" jacobian="dense"/>
<worldbody><geom type="plane" size="5 5 .1"/>
<body pos="0 0 0.0995"><freejoint/><geom type="sphere" size="0.1" density="1000"/></body></worldbody></mujoco>"""


def solve(solver, vx, vz):
    m = mujoco.MjModel.from_xml_string(XML.format(s=solver)); d = mujoco.MjData(m)
    d.qvel[0], d.qvel[2] = vx, vz
    mujoco.mj_forward(m, d)
    return m, d


def exact_normal_force(m, d):
    """minimise 1/2 f'(A+R)f + b'f over the cone |f_t| <= mu f_n, for diagonal A+R with equal tangential entries"""
    J = d.efc_J.reshape(d.nefc, m.nv); M = np.zeros((m.nv, m.nv))
    for i, e in enumerate(np.eye(m.nv)):
        r = np.zeros(m.nv); mujoco.mj_mulM(m, d, r, e); M[i] = r
    H = J @ np.linalg.solve(M, J.T) + np.diag(d.efc_R); b = J @ d.qacc_smooth - d.efc_aref
    A = np.diag(H); assert np.abs(H - np.diag(A)).max() < 1e-9 * A.max() and abs(A[1] - A[2]) < 1e-9 * A.max()
    mu, t = d.contact[0].friction[0], np.hypot(b[1], b[2])
    n = max(0.0, -b[0] / A[0])
    if t / A[1] <= mu * n: return n, b[0]                                  # sticking
    return max(0.0, (mu * t - b[0]) / (A[0] + mu * mu * A[1])), b[0]       # on the cone surface


if __name__ == "__main__":
    print("MuJoCo", mujoco.__version__)
    print("  vx    vz |     b_n | normal force: exact    Newton        CG       PGS")
    for vx in (0.5, 1.0, 2.0):
        for vz in (0.0, 0.1, 0.2, 0.5):
            f = {}
            for s in ("Newton", "CG", "PGS"):
                m, d = solve(s, vx, vz); f[s] = d.efc_force[0]
                if s == "Newton": ex, bn = exact_normal_force(m, d)
            print(f"{vx:4.1f} {vz:5.2f} | {bn:7.2f} | {ex:19.4f} {f['Newton']:9.4f} {f['CG']:9.4f} {f['PGS']:9.4f}"
                  + ("   <-- PGS stuck at zero" if ex > 1e-6 and f['PGS'] == 0 else ""))
