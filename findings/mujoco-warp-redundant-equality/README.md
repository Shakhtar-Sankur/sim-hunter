# MuJoCo Warp: a redundant connect or weld gives huge force sensor readings

**Status:** found by Sim Hunter on 26 December 2026 in mujoco-warp 4.2.0; the same on `main` (f2d09ae, 21 December). Reported
as [google-deepmind/mujoco_warp#2227](https://github.com/google-deepmind/mujoco_warp/issues/2227); not yet confirmed by the maintainers.

Body `a` is fixed to the world and weighs 1 N, so the force sensor on it must read 1. A `connect` or `weld` joins it, by
sites, to another fixed body a short distance away:

| Distance between the sites | MuJoCo | MuJoCo Warp |
|---|---:|---:|
| 0 | 1 | 1 |
| 1 mm | 1 | **-2.6e15** |
| 10 cm | 1 | **-2.6e17** |

**Cause.** Neither body can move relative to the other, so the constraint cannot do anything. MuJoCo removes such rows
(their Jacobian is zero). MuJoCo Warp keeps them. Because the distance is not zero, they get a large force, which acts on
no joint and so leaves the motion correct, but `rne_postconstraint` still adds it to `cfrc_ext`. Force and torque sensors
then read it. The same happens for two bodies fixed to the same sliding link.

**When it matters.** Only when a constraint joins two parts that are already rigid relative to each other and the sites
do not coincide. That is an unusual model, but it is easy to create by removing a joint, and nothing warns about it.

Run `python repro.py`; the recorded output is in `output.txt`.
