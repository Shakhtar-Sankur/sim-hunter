# MuJoCo 4.2.0: the CG solver can change total linear momentum when only internal contact forces act

**Status: found by Sim Hunter, reproduced standalone, not yet reported upstream.** Related but different: issue #3628
(Newton ending at an unconverged qacc, fixed in November 2026) and #2313 (float32 early termination); neither mentions
momentum, and the documentation does not say what conservation properties an unconverged solve keeps.

## What happens

Three free bodies touching each other, zero gravity, default settings except `solver="CG"`. One step changes the total
linear momentum by **1.26e-5 kg m/s**; Newton and PGS keep it to 1e-15.

```
python repro.py
MuJoCo 4.2.0
CG     contacts 2  iterations  31  momentum change 1.26e-05 kg m/s   timestep * net residual 1.26e-05
Newton contacts 2  iterations   3  momentum change 8.88e-16 kg m/s   timestep * net residual 6.27e-17
PGS    contacts 2  iterations   6  momentum change 0.00e+00 kg m/s   timestep * net residual 2.22e-18
CG, qacc rebuilt from qfrc_constraint: momentum change 8.88e-16 kg m/s
```

## Why

CG stops on its improvement criterion while the optimality residual `r = M qacc - qfrc_smooth - qfrc_constraint` is
still nonzero, and the step integrates `qacc`. `r` is not of the form `J^T f`, so it acts as an extra force that is not
balanced; the momentum change equals `timestep * sum of the linear parts of r` (matches to six digits). The residual sits
only on the bodies in contact. The state is taken mid-simulation including `qacc_warmstart`; a cold start gives a much
smaller error, and two-body contacts did not show it in 1,500 trials.

Tightening `tolerance` and `iterations` does not remove it; tightening `ls_tolerance` reduces it about 1000-fold.

## How it was found

In 777 random scenes, momentum checks on zero-gravity colliding clouds flagged 6 of 53 CG runs, 0 of 75 Newton runs and
0 of 72 PGS runs. The flagged scene was reduced to the three touching bodies at the step where it happens.

## Possible remedy (prototype)

Integrate `qacc_smooth + M^-1 qfrc_constraint` instead of the solver's `qacc` (one extra solve with M per step). Internal
forces then stay balanced by construction: on four flagged scenes the momentum drift fell from up to 1.2e-5 to 1e-15,
and positions stayed as close to a tightly converged Newton reference as plain CG (or closer).
