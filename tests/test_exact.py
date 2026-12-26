"""Exact checks on MuJoCo itself, and on Sim Hunter's own machinery."""
import numpy as np
import mujoco

import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from simhunter.scenes import random_scene, to_xml, quat_to_mat, quat_mul
from simhunter.hunt import run, gap, hunt


def test_free_fall_matches_semi_implicit_euler_exactly():
    """With integrator Euler (semi-implicit) a falling body has v_n = -g n dt and z_n = z0 - g dt^2 n(n+1)/2 exactly."""
    xml = ('<mujoco><option gravity="0 0 -9.81" timestep="0.001" integrator="Euler"/><worldbody><body pos="0 0 1">'
           '<freejoint/><geom type="box" size=".1 .2 .3" mass="1"/></body></worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m)
    n = 1000
    for _ in range(n): mujoco.mj_step(m, d)
    assert abs(d.qpos[2] - (1 - 9.81 * 1e-6 * n * (n + 1) / 2)) < 1e-12
    assert abs(d.qvel[2] + 9.81 * 1e-3 * n) < 1e-12


def test_rotation_helpers():
    q = np.array([0.3, -0.4, 0.5, 0.7]); q /= np.linalg.norm(q)
    R = quat_to_mat(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-14) and abs(np.linalg.det(R) - 1) < 1e-14
    p = np.array([0.1, 0.9, -0.2, 0.4]); p /= np.linalg.norm(p)
    assert np.allclose(quat_to_mat(quat_mul(q, p)), R @ quat_to_mat(p), atol=1e-14)


def test_contact_free_scene_is_invariant_to_rounding():
    """No contacts: translating, rotating (gravity included) and reordering must agree to rounding."""
    for seed in range(200):
        s = random_scene(seed)
        if not s['contact']:
            r = hunt(seed)
            assert all(v['gap'] < 1e-9 for v in r['results'].values()), r
            return
    raise AssertionError('no contact-free scene in the first 200 seeds')


def test_momentum_conserved_with_newton_in_colliding_cloud():
    for seed in range(400):
        s = random_scene(seed)
        if s['kind'] == 'cloud':
            s['solver'] = 'Newton'
            _, _, _, (p0, p1) = run(s, momentum=True)
            assert np.abs(p1 - p0).max() < 1e-12
            return


def test_sliding_sphere_contact_force_matches_hand_solution():
    """Newton and CG give the hand-derived normal force; PGS is covered in findings/mujoco-pgs-cone-tip."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'findings', 'mujoco-pgs-cone-tip'))
    import repro
    for vx, vz in ((0.5, 0.0), (1.0, 0.2), (2.0, 0.5)):
        for solver in ('Newton', 'CG'):
            m, d = repro.solve(solver, vx, vz)
            assert abs(d.efc_force[0] - repro.exact_normal_force(m, d)[0]) < 1e-5


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'): f(); print('ok', name)
