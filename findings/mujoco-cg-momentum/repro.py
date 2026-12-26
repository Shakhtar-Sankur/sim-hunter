"""MuJoCo CG solver: one step changes total linear momentum although only contact forces between the bodies act.

Three free bodies touching each other, zero gravity, default solver settings except solver="CG". Contact forces are
equal and opposite, so the total linear momentum must not change. Newton and PGS keep it constant to rounding (1e-15);
CG changes it by about 1e-5 kg m/s in a single step.

Cause: CG stops on its improvement criterion while the residual of the optimality condition,
    r = M qacc - qfrc_smooth - qfrc_constraint,
is still nonzero, and the step integrates qacc. r is not of the form J^T f, so it acts as an extra, unbalanced
force; the momentum change equals timestep * (sum of the linear parts of r over the bodies). The state below is
taken mid-simulation, including the warm start that CG starts from; starting CG cold gives a much smaller error.

Possible remedy shown here: integrate qacc_smooth + M^-1 qfrc_constraint instead (one extra solve with M), which
keeps internal forces balanced by construction.

Run: python repro.py   (needs: pip install mujoco numpy)
"""
import numpy as np, mujoco

XML = """<mujoco>
  <option gravity="0 0 0" timestep="0.005" integrator="Euler" cone="elliptic" solver="{solver}"/>
  <worldbody>
    <body name="b0"><freejoint/><geom type="cylinder" size="0.0562 0.0576" density="414.2" friction="0.708 0.005 0.0001"/></body>
    <body name="b1"><freejoint/><geom type="ellipsoid" size="0.0744 0.0818 0.0928" density="2379.8" friction="0.514 0.005 0.0001"/></body>
    <body name="b2"><freejoint/><geom type="cylinder" size="0.1013 0.0626" density="2940.9" friction="0.861 0.005 0.0001"/></body>
  </worldbody>
</mujoco>"""
QPOS = [
    [0.09603152623774709, 0.0817301851804281, 0.09616872997722996, -0.21896854367543372, 0.783731332258765, 0.5715790641695896, 0.10542935606166684],
    [-0.12471595638478195, -0.0525089393282272, -0.11974843424716008, -0.41652875209265383, 0.19610945167599111, -0.6392512303118614, 0.6159567729867489],
    [-0.026657519812721076, 0.010252240045672094, 0.016282074874485325, 0.2283110130717242, 0.5711029058878629, -0.4026482518395445, 0.6779306288162235]]
QVEL = [
    [0.3683123418678229, -0.46842017655151225, 0.29603830695174005, 6.153462146218107, 0.7095776942991088, -12.828929490926727],
    [0.17565084873283418, 0.06932092292551623, 0.01247943964175158, -2.2366865902985085, 4.788071561036002, 0.631396683740097],
    [0.524883167326887, -0.3487033264422141, 0.06063122324322311, -4.6444193371128835, 4.653659242205708, 0.9376626021187867]]
WARM = [
    [3.915067325405596, 0.7566320141785268, 20.777498365382908, -419.46368721754715, 507.6847464353577, -88.87225027079931],
    [-0.022679825774357537, 0.01590249386911738, -0.24058107423225034, -0.855933632834754, -0.19384661899297212, -5.237530812182055],
    [-2.473962204390432, -1.259842343842079, -0.015307094478737644, 11.603746351326874, -1.2332122949970732, 9.757814637502978]]


def make(solver):
    m = mujoco.MjModel.from_xml_string(XML.format(solver=solver)); d = mujoco.MjData(m)
    for i in range(3):
        d.qpos[7*i:7*i+7] = QPOS[i]; d.qvel[6*i:6*i+6] = QVEL[i]; d.qacc_warmstart[6*i:6*i+6] = WARM[i]
    return m, d


def momentum(m, d):
    return sum(m.body_mass[i + 1] * d.qvel[6*i:6*i+3] for i in range(3))


def one_step(solver, rebuild_qacc=False, tolerance=None):
    m, d = make(solver)
    if tolerance is not None: m.opt.tolerance = tolerance
    mujoco.mj_forward(m, d)
    p0 = momentum(m, d)
    Mq = np.zeros(m.nv); mujoco.mj_mulM(m, d, Mq, d.qacc)
    r = Mq - d.qfrc_smooth - d.qfrc_constraint
    net_r = sum(r[6*i:6*i+3] for i in range(3))
    if rebuild_qacc:
        a = np.zeros((1, m.nv)); mujoco.mj_solveM(m, d, a, d.qfrc_constraint.reshape(1, -1))
        d.qacc[:] = d.qacc_smooth + a[0]
    mujoco.mj_Euler(m, d)
    return momentum(m, d) - p0, m.opt.timestep * net_r, int(d.ncon), int(d.solver_niter[0])


if __name__ == "__main__":
    print("MuJoCo", mujoco.__version__)
    for solver in ("CG", "Newton", "PGS"):
        dp, dtr, ncon, niter = one_step(solver)
        print(f"{solver:6s} contacts {ncon}  iterations {niter:3d}  momentum change {np.abs(dp).max():.2e} kg m/s"
              f"   timestep * net residual {np.abs(dtr).max():.2e}")
    for tol in (1e-10, 1e-12, 1e-15):
        print(f"CG with tolerance {tol:.0e}: momentum change {np.abs(one_step('CG', tolerance=tol)[0]).max():.2e} kg m/s")
    dp, _, _, _ = one_step("CG", rebuild_qacc=True)
    print(f"CG, qacc rebuilt from qfrc_constraint: momentum change {np.abs(dp).max():.2e} kg m/s")
