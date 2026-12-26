"""The jointed-robot reference against hand-derived answers, and proof that a planted error is caught."""
import os, sys, copy, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from simhunter import articulated as A


def link(parent, pos, L, m, joint='hinge'):
    j = dict(type=joint, pos=np.zeros(3), axis=np.array([0., 1, 0]), armature=0., damping=0., stiffness=0., ref=0., springref=0.)
    return dict(parent=parent, pos=np.array(pos, float), quat=np.array([1., 0, 0, 0]), mass=m, ipos=np.array([0, 0, -L]), iquat=np.array([1., 0, 0, 0]),
                inertia=np.full(3, 1e-12), joints=[j], gravcomp=0., site=dict(pos=np.zeros(3), quat=np.array([1., 0, 0, 0])))


def robot(bodies, q, v):
    n = len(v); return dict(seed=0, bodies=bodies, gravity=A.G0, motors=[], q=np.array(q, float), v=np.array(v, float), f=np.zeros(n), x=np.zeros((len(bodies), 6)))


def test_pendulum():                 # point mass on a rod: q'' = -(g/L) sin q
    assert abs(A.exact_acc(robot([link(-1, [0, 0, 0], .7, 2.)], [.6], [1.3]))[0] + 9.81/.7*np.sin(.6)) < 1e-9


def test_double_pendulum():          # textbook equations, absolute angles t1, t2
    L1, L2, m1, m2, t1, t2, w1, w2, g = .7, .4, 2., 3., .6, -.9, 1.3, -2.1, 9.81; c, s = np.cos(t1-t2), np.sin(t1-t2)
    M = np.array([[(m1+m2)*L1**2, m2*L1*L2*c], [m2*L1*L2*c, m2*L2**2]]); f = np.array([-m2*L1*L2*s*w2**2-(m1+m2)*g*L1*np.sin(t1), m2*L1*L2*s*w1**2-m2*g*L2*np.sin(t2)])
    a = np.linalg.solve(M, f); got = A.exact_acc(robot([link(-1, [0, 0, 0], L1, m1), link(0, [0, 0, -L1], L2, m2)], [t1, t2-t1], [w1, w2-w1]))
    assert np.abs(np.array([got[0], got[0]+got[1]]) - a).max() < 1e-8


def test_free_spin():                # torque-free top: Euler's equations in the body frame
    b = link(-1, [0, 0, 0], 0., 1.); b.update(joints=[dict(type='free')], inertia=np.array([1., 2, 2.5]), ipos=np.zeros(3)); w = np.array([.3, -1.1, .7]); I = b['inertia']
    got = A.exact_acc(robot([b], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, *w])); assert np.abs(got[3:] + np.cross(w, I*w)/I).max() < 1e-12 and np.abs(got[:3]-A.G0).max() < 1e-12


def test_mujoco_agrees(): assert all(v < 1e-7 for seed in range(25) for v in A.check(seed).values())


def test_planted_error_is_caught():  # one link 0.1% heavier than the reference believes
    keep = A.robot_xml
    def heavy(r, *a, **k): r = copy.deepcopy(r); r['bodies'][-1]['mass'] *= 1.001; return keep(r, *a, **k)
    A.robot_xml = heavy
    try: assert sum(A.check(seed)['mass matrix'] > 1e-8 for seed in range(20)) >= 15
    finally: A.robot_xml = keep


if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'): f(); print('ok', n)
