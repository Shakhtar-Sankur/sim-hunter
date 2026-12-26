# Sim Hunter

Automatic physics-law testing for the simulators robots are trained in.

Humanoid and manipulation robots learn in simulation before they touch the real world. If a simulator breaks a law of
physics, the robot learns something false. Sim Hunter generates thousands of random scenes and checks rules that every
correct simulator must keep:

- moving the whole scene changes nothing but the coordinates;
- rotating the whole scene, gravity included, changes nothing but the coordinates;
- listing the bodies in a different order changes nothing;
- with no gravity and no ground, contact forces between bodies are equal and opposite, so total linear momentum is
  conserved;
- simple cases match exact answers (for example, free fall under semi-implicit Euler is reproduced to 1e-12).

Contact-rich scenes are chaotic, so a raw comparison would flag everything. Each transformed run is compared with the
same scene with every body nudged by 1e-12 m in its own random direction; only differences more than 1000 times that
spread (and above 1e-9 m) count. Known, documented approximations are labelled, not reported: MuJoCo's pyramidal
friction cone uses tangent directions tied to the world frame, so rotation results with `cone="pyramidal"` are recorded
as expected, and the convex collider runs at `ccd_tolerance` 1e-12 so findings reflect the physics rather than the
collision tolerance.

## Status (December 2026)

777 random scenes on MuJoCo 4.2.0 (Google DeepMind): free bodies, stacks and colliding clouds; Newton, CG and PGS
solvers; Euler, implicit, implicitfast and RK4. 34 checks were flagged. Each was rerun with the solver `tolerance`
tightened from 1e-8 to 1e-15:

| check | flagged | gone with tight tolerance | still open |
|---|---|---|---|
| momentum (all CG) | 6 | 6 | 0 |
| reorder (all PGS) | 21 | 19 | 2 (seeds 161, 550), explained below |
| translate (CG 3, PGS 2, Newton 1) | 6 | 5 | 1 (seed 9; also with Newton, from contact depths differing by 1e-9 m) |
| rotate (PGS) | 1 | 1 | 0 |

**Main finding: with elliptic friction cones, PGS can get stuck at zero contact force when the solution is not zero**,
whatever the tolerance. Shown on one sliding sphere against a hand-derived solution, traced to the line of code, with a
prototype fix: [findings/mujoco-pgs-cone-tip](findings/mujoco-pgs-cone-tip). Reported as [google-deepmind/mujoco#4247](https://github.com/google-deepmind/mujoco/issues/4247); not yet confirmed by
the maintainers.

A smaller observation: at its default tolerance CG can change total linear momentum by about 1e-5 kg m/s in one
step when only internal contact forces act, because the leftover solver error is not a balanced force; Newton and PGS
conserve it to 1e-15. Reproducer and a prototype remedy: [findings/mujoco-cg-momentum](findings/mujoco-cg-momentum).

Next: articulated robots (joint chains, actuators), exact analytic cases (pendulum period, torque-free top), and the
same tests on PyBullet, Drake, Genesis and Brax.

## Run

```bash
pip install mujoco numpy
python -m simhunter.hunt 0 1000 results.jsonl     # seeds 0-999; flagged scenes are printed and saved in full
python tests/test_exact.py                         # or: python -m pytest tests
```

## License

MIT. Copyright (c) 2026 Sankur Kundu.
