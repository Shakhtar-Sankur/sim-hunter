# Newton's Featherstone engine loses accuracy for fixed robots away from the world origin

**Newton 1.9.0 and main (da8c7b5), CPU, 32-bit.** A two-link arm (10 cm, 100 g links), hinged to the world, held level and
released from rest. Where it stands cannot change its motion. `repro.py` prints:

| Distance from the origin | Exact | Featherstone | Steel |
|---:|---|---|---|
| 0 m | 126.13, -168.17 | 126.13, -168.18 | 126.13, -168.17 |
| 10 m | 126.13, -168.17 | 125.50, -166.09 | 126.13, -168.17 |
| 100 m | 126.13, -168.17 | 99.54, -84.78 | 126.13, -168.17 |
| 1000 m | 126.13, -168.17 | nan, nan | 126.15, -168.17 |

(rad/s² of the two joints.) With 1 m, 1 kg links the error is 0.2 % at 100 m and 14 % at 1000 m.

**Cause.** `eval_rigid_id` and its per-joint version move the solve frame to the root's centre of mass only when the root joint
is `FREE` or `DISTANCE`. For every other root it stays at the world origin, so each moment arm carries the distance to the
origin and the mass matrix is the small difference of large 32-bit numbers.

**Fix tried** (`fix.patch`): use the root's centre of mass for every articulation. At 100 m the error falls from 5e-1 to 1e-5,
and at 1000 m from nan to 1e-4.

**How it was found.** One of 450 random robots was off by twice the rounding limit (robot 260 in
[`newton_articulated.py`](../../simhunter/newton_articulated.py)). Tracing it led here; with the fix it is within the limit.

Reported as [newton-physics/newton#6266](https://github.com/newton-physics/newton/issues/6266); not yet confirmed by the maintainers.
