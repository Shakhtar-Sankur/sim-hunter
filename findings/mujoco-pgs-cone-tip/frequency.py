"""How often PGS is more than 1% off in ordinary stepping (MuJoCo default tolerance, iterations and warm start), on
states where tightly converged Newton and CG agree. Takes a few minutes. Run from the repository root."""
import sys, os, collections
import numpy as np, mujoco
sys.path.insert(0, os.getcwd())
from simhunter import scenes
def build(s, solver=None, tol=None, it=None, **kw):
    s = dict(s); 
    if solver: s['solver'] = solver
    m = mujoco.MjModel.from_xml_string(scenes.to_xml(s, **kw)); d = mujoco.MjData(m)
    if tol is not None: m.opt.tolerance = tol
    if it: m.opt.iterations = it
    for b in s['bodies']:
        j = m.body(b['name']).jntadr[0]; q = m.jnt_dofadr[j]; d.qvel[q:q+3] = b['v']; d.qvel[q+3:q+6] = b['w']
    return m, d
tot=collections.Counter(); bad=collections.Counter()
for seed in range(30000,30500):
    s=scenes.random_scene(seed)
    if not s['contact']: continue
    s['integrator']='Euler'
    for cone in ('elliptic','pyramidal'):
        s['cone']=cone; m,d=build(s,'PGS'); mn,dn=build(s,'Newton',1e-14,500); mc,dc=build(s,'CG',1e-14,5000)   # PGS: MuJoCo defaults, own warm start
        for k in range(min(s['steps'],200)):
            mujoco.mj_forward(m,d)
            if d.ncon:
                for a,b in ((mn,dn),(mc,dc)): b.qpos[:]=d.qpos; b.qvel[:]=d.qvel; mujoco.mj_forward(a,b)
                sc=np.abs(dn.qacc).max()+1e-9
                if np.abs(dc.qacc-dn.qacc).max()/sc<1e-6:
                    tot[cone]+=1; bad[cone]+=np.abs(d.qacc-dn.qacc).max()/sc>1e-2
            d.qacc_warmstart[:]=d.qacc; mujoco.mj_Euler(m,d)
for c in tot: print(c,'normal stepping, default settings:',bad[c],'of',tot[c],'contact states have PGS >1% off',f'({100*bad[c]/tot[c]:.1f}%)')
