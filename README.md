<img src="assets/banner.jpg" alt="Sim Hunter: 38,800 physics checks on 2,000 random robots in MuJoCo" width="100%">

# Sim Hunter

By **[Sankur Kundu](https://shakhtar-sankur.github.io)**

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

Next: joint limits, tendons and closed loops, and the same tests on other simulators.

## Jointed robots

`simhunter/articulated.py` builds random robots (arms, legs, floating bodies; hinge, slide and ball joints; springs,
dampers, armature, motors, position and velocity servos, gravity compensation) and compares MuJoCo with a separate
derivation of their motion from Newton-Euler mechanics. The reference reads only the robot's description, and is itself
tested on a pendulum, a double pendulum and a free-spinning body worked out by hand.

**MuJoCo 4.2.0 passes: 2,000 robots, 38,800 checks, no new defect.** The mass matrix, accelerations, energies, inverse
dynamics, the motion, force and torque sensors and the implicit integrator agree with the reference; see
[results/mujoco-4.2.0-articulated.txt](results/mujoco-4.2.0-articulated.txt).

One known limitation shows up clearly. With gravity compensation (`gravcomp`), force and torque sensors leave out the
compensation force: an arm held up by `gravcomp="1"` reads 9.81 N at its joint, and the same arm held up by the same
force through `xfrc_applied` reads 0 N. MuJoCo's API notes already say that gravity compensation is "not yet collected",
so this is not counted as a finding. Those sites are compared without the compensation force and listed separately. A
tested implementation is proposed in [google-deepmind/mujoco#4249](https://github.com/google-deepmind/mujoco/issues/4249).

Reading the code for that turned up a separate bug: a negative `gravcomp` is ignored unless some other body has a
positive one. The fix is submitted as [google-deepmind/mujoco#4248](https://github.com/google-deepmind/mujoco/pull/4248).
Neither has been reviewed yet.

Not covered yet: contacts between robot links, joint limits, tendons and closed loops.

## MuJoCo Warp

[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) is the GPU version of MuJoCo, by NVIDIA and Google
DeepMind. It was run here on its CPU device.

- `simhunter/warp_articulated.py` compares it with the same independent reference, with three worlds in each batch.
  60 robots, 1,680 checks: no difference beyond what 32-bit numbers allow.
- `simhunter/warp_features.py` mixes rarely combined features at random (tendons, limits, linkages, muscles, fluid drag,
  actuator types, disabled options) and compares it with MuJoCo. This found one defect: a `connect` or `weld` between two
  parts that are already rigidly joined gives force sensor readings around 1e17:
  [findings/mujoco-warp-redundant-equality](findings/mujoco-warp-redundant-equality), reported as
  [google-deepmind/mujoco_warp#2227](https://github.com/google-deepmind/mujoco_warp/issues/2227).
- **Newton 1.9.0** (NVIDIA, Google DeepMind and Disney Research): one new fault. Its **Featherstone** engine loses accuracy for
  fixed robots that stand away from the world origin: a small arm is 1 % wrong at 10 m, 50 % wrong at 100 m, and gives nan at
  1 km, while its Steel and MuJoCo engines stay right. Cause found and a fix tested:
  [findings/newton-featherstone-far-from-origin](findings/newton-featherstone-far-from-origin),
  reported as [newton-physics/newton#6266](https://github.com/newton-physics/newton/issues/6266). Everything else tested agrees:
  - 280 random jointed robots, 2,975 checks across its Featherstone, Steel and MuJoCo engines ([results](results/newton-1.9.0-articulated.txt));
  - its Kamino engine, 292 checks, plus sliding, rolling and collisions in Kamino, Steel, MuJoCo and XPBD
    ([results](results/newton-1.9.0-contacts-kamino.txt)).
  - On the way the tool found, by itself, a fault that was already reported
    ([newton#5562](https://github.com/newton-physics/newton/issues/5562)): two hinges on one body that are not at right angles.

## Run

```bash
pip install mujoco numpy
python -m simhunter.hunt 0 1000 results.jsonl     # seeds 0-999; flagged scenes are printed and saved in full
python -m simhunter.articulated 0 500              # 500 random jointed robots, about a minute
python -m simhunter.warp_features 0 40             # needs: pip install mujoco-warp
python -m simhunter.newton_articulated 0 70 0      # needs: pip install "newton[sim]"
python -m simhunter.newton_contacts "Steel,XPBD"   # sliding and rolling; newton_momentum and newton_kamino run the same way
python tests/test_exact.py && python tests/test_articulated.py
```

## License

MIT. Copyright (c) 2026 Sankur Kundu.
