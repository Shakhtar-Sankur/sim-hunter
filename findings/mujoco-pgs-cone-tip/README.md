# MuJoCo 4.2.0: PGS with elliptic cones can get stuck at zero contact force

**Status: found by Sim Hunter, reproduced standalone with a hand-derived solution, reported as [google-deepmind/mujoco#4247](https://github.com/google-deepmind/mujoco/issues/4247), not yet confirmed.** No
matching issue or changelog entry was found; commit e96607583 (in 4.2.0) fixed a different PGS problem, forces outside
the cone.

With `cone="elliptic"`, the PGS solver can leave a contact at zero force when the solution of the contact problem is not
zero. It then stops there for any `tolerance` and any number of `iterations`.

One sphere sliding on a plane is enough. That problem is diagonal, so the solution can be written down by hand; Newton
and CG reproduce it, PGS returns 0 whenever the unconstrained normal force is zero (`b_n > 0`):

```
MuJoCo 4.2.0
  vx    vz |     b_n | normal force: exact    Newton        CG       PGS
 0.5  0.00 |  -11.09 |             57.4064   57.4064   57.4064   57.4064
 0.5  0.10 |   -0.56 |             47.9235   47.9235   47.9235   47.9235
 0.5  0.20 |    9.96 |             38.4405   38.4405   38.4405    0.0000   <-- PGS stuck at zero
 0.5  0.50 |   41.54 |              9.9918    9.9918    9.9918    0.0000   <-- PGS stuck at zero
 1.0  0.00 |  -11.09 |            104.8210  104.8210  104.8210  104.8210
 1.0  0.10 |   -0.56 |             95.3381   95.3381   95.3381   95.3381
 1.0  0.20 |    9.96 |             85.8552   85.8552   85.8552    0.0000   <-- PGS stuck at zero
 1.0  0.50 |   41.54 |             57.4064   57.4064   57.4064    0.0000   <-- PGS stuck at zero
 2.0  0.00 |  -11.09 |            199.6502  199.6502  199.6502  199.6502
 2.0  0.10 |   -0.56 |            190.1673  190.1673  190.1673  190.1673
 2.0  0.20 |    9.96 |            180.6844  180.6844  180.6844    0.0000   <-- PGS stuck at zero
 2.0  0.50 |   41.54 |            152.2356  152.2356  152.2356    0.0000   <-- PGS stuck at zero
```

**Cause.** In `pgsUpdateElliptic3` (and `pgsUpdateEllipticGeneral`), when the normal force is below `mjMINVAL` only the
normal is updated, `fblk[0] -= res[0]*arinv`, clamped at 0, and friction is then zeroed because the normal is zero. If
`res[0] > 0` the block stays at the cone tip. But the tip is optimal only if `|mu * res_t| <= res[0]`; when the contact
slides fast enough, moving along the cone surface lowers the cost. The documentation describes the ray + ellipsoid
update as the way to avoid PGS getting stuck on elliptic cones; the tip is the case it does not cover, since there is no
"ray through the current solution" there. The code is the same in 4.2.0 and on main (checked 26 December 2026).

**How often.** 1,358 contact states from random scenes, on which Newton and CG agree, with PGS run to tolerance 1e-14:
PGS forces were wrong by more than 0.1% in 83, and in all 83 a contact was trapped at the tip. In ordinary stepping with
default settings, PGS accelerations were more than 1% off in 8.8% of 46,558 elliptic contact states (this figure also
includes ordinary tolerance error; the same count for pyramidal cones was 1.7%).

**Possible fix.** At zero force, if `|mu * res_t| > res[0]`, first step along the cone ray
`v = (1, -mu^2 res_t / |mu * res_t|)`, with the usual exact line search, then do the friction update as now. In a Python
re-implementation of the PGS sweep this took the number of wrong states from 85 to 0 of 1,358.

## What it does not mean

- PGS is not MuJoCo's default solver (Newton is), and pyramidal cones, the default, are not affected by this mechanism.
- The case needs a contact that is separating while it slides. There, MuJoCo's convex contact model gives a non-zero
  force where textbook dry friction would give none, so this is not a claim that Newton's force is closer to a real
  sliding ball. The point is that PGS does not solve the problem the model defines, and that the result then depends on
  the order in which bodies are listed.
- The fix was tested in a Python copy of the algorithm, not in MuJoCo's C code.

## How it was found

Two random scenes gave different motion (2 mm and 0.2 mm) when the bodies were listed in a different order, only with
PGS, and unlike the other reorder flags the gap did not shrink with the tolerance.

## Files

`repro.py` (standalone), `prototype_fix.py` (the 1,358 states, about a minute), `frequency.py` (the 8.8% figure).
