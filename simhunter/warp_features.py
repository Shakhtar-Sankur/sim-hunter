"""Random mixtures of MuJoCo features, MuJoCo Warp against standard MuJoCo. A mismatch is a lead, not a finding: it still
has to be reduced and settled by hand."""
import sys, json, collections, traceback
import numpy as np, mujoco, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
from simhunter.articulated import random_robot, dofs, unit

FLAGS = ['spring', 'damper', 'gravity', 'limit', 'equality', 'frictionloss', 'actuation', 'clampctrl', 'refsafe', 'eulerdamp', 'contact', 'filterparent']


def f(a): return ' '.join(f'{float(x):.9g}' for x in np.atleast_1d(a))


def rich_xml(seed):
    r = random_robot(seed, motors=False); rng = np.random.default_rng(seed + 31337); P = lambda p: rng.random() < p; U = rng.uniform; B = r['bodies']; kids = {i: [] for i in range(-1, len(B))}; feats = []
    for i, b in enumerate(B): kids[b['parent']].append(i)
    scal, balls = [], []

    def body(i):
        b = B[i]; s = f'<body name="b{i}" pos="{f(b["pos"])}" quat="{f(b["quat"])}" gravcomp="{b["gravcomp"]}">'
        for k, j in enumerate(b['joints']):
            n = f'j{i}_{k}'
            if j['type'] == 'free': s += f'<freejoint name="{n}"/>'; continue
            s += f'<joint name="{n}" type="{j["type"]}" pos="{f(j["pos"])}" armature="{f(j["armature"])}" damping="{f(j["damping"])}"'
            if j['type'] == 'ball':
                balls.append(n)
                if P(.3): s += f' range="0 {U(.3, 2):.3f}"'
            else:
                scal.append(n); s += f' axis="{f(j["axis"])}" stiffness="{f(j["stiffness"])}" ref="{f(j["ref"])}" springref="{f(j["springref"])}"'
                if P(.4): a = U(-1, .5); s += f' range="{a:.4f} {a+U(.1, 1):.4f}" margin="{U(0, .1) if P(.3) else 0:.4f}"'
                if P(.2): s += f' actuatorfrcrange="{-U(.1, 3):.3f} {U(.1, 3):.3f}"'
                if P(.2): s += ' actuatorgravcomp="true"'
            if P(.25): s += f' frictionloss="{U(.01, 1):.4f}"'
            s += '/>'
        s += f'<inertial pos="{f(b["ipos"])}" quat="{f(b["iquat"])}" mass="{f(b["mass"])}" diaginertia="{f(b["inertia"])}"/>'
        s += f'<site name="s{i}" pos="{f(b["site"]["pos"])}" quat="{f(b["site"]["quat"])}"/>'
        if P(.4): s += f'<geom name="w{i}" type="{rng.choice(["sphere", "cylinder"])}" size="{U(.02, .08):.4f} .1" pos="{f(U(-.2, .2, 3))}" contype="0" conaffinity="0" mass="0"/>'
        if P(.3): s += f'<geom name="e{i}" type="{rng.choice(["ellipsoid", "box", "capsule"])}" size=".05 .08 .12" pos="{f(U(-.1, .1, 3))}" quat="{f(unit(rng, 4))}" contype="0" conaffinity="0" mass="0"' + (' fluidshape="ellipsoid"' if P(.6) else '') + '/>'
        return s + ''.join(body(c) for c in kids[i]) + '</body>'
    wb = ''.join(body(i) for i in kids[-1]); n = len(B); ten = ''; tn = []
    for t in range(int(rng.integers(0, 4))):
        at = f'name="t{t}"'
        if P(.5): at += f' stiffness="{U(.5, 30):.3f}"' + (f' springlength="{U(.1, .5):.3f}"' if P(.5) else '')
        if P(.4): at += f' damping="{U(.01, 2):.3f}"'
        if P(.3): a = U(-.3, .4); at += f' range="{a:.3f} {a+U(.1, .6):.3f}"'
        if P(.25): at += f' frictionloss="{U(.01, .5):.3f}"'
        if P(.2): at += f' armature="{U(.001, .05):.4f}"'
        if P(.5) and scal: ten += f'<fixed {at}>' + ''.join(f'<joint joint="{j}" coef="{U(-2, 2):.3f}"/>' for j in rng.choice(scal, min(len(scal), int(rng.integers(1, 4))), replace=False)) + '</fixed>'
        elif n >= 2:
            path = [int(x) for x in rng.permutation(n)[:int(rng.integers(2, min(n, 4)+1))]]; e = f'<site site="s{path[0]}"/>'
            for p in path[1:]:
                if P(.4) and f'name="w{p}"' in wb and p != path[0]: e += f'<geom geom="w{p}"/>'
                elif P(.2): e += f'<pulley divisor="{U(1, 3):.2f}"/><site site="s{path[0]}"/>'
                e += f'<site site="s{p}"/>'
            ten += f'<spatial {at}>{e}</spatial>'
        else: continue
        tn.append(f't{t}')
    act = ''; na = 0
    for a in range(int(rng.integers(0, 5))):
        tr = str(rng.choice(['joint', 'jointinparent', 'tendon', 'site', 'ball'])); g = f'gear="{f(U(-2, 2, 6))}"'
        if tr in ('joint', 'jointinparent') and scal: T = f'{tr}="{rng.choice(scal)}" {g}'
        elif tr == 'ball' and balls: T = f'{rng.choice(["joint", "jointinparent"])}="{rng.choice(balls)}" {g}'
        elif tr == 'tendon' and tn: T = f'tendon="{rng.choice(tn)}" {g}'
        elif tr == 'site': T = f'site="s{rng.integers(n)}" {g}' + (f' refsite="s{rng.integers(n)}"' if P(.5) else '')
        else: continue
        L = (f' ctrlrange="{-U(.1, 1):.3f} {U(.1, 1):.3f}"' if P(.4) else '') + (f' forcerange="{-U(.1, 2):.3f} {U(.1, 2):.3f}"' if P(.4) else ''); k = str(rng.choice(['general', 'general', 'position', 'intvelocity', 'damper', 'cylinder', 'muscle']))
        if k == 'general':
            dy = str(rng.choice(['none', 'integrator', 'filter', 'filterexact'])); L += f' dyntype="{dy}" gaintype="{rng.choice(["fixed", "affine"])}" biastype="{rng.choice(["none", "affine"])}" gainprm="{f(U(-2, 2, 3))}" biasprm="{f(U(-2, 0, 3))}"'
            if dy != 'none': L += f' dynprm="{U(.02, 1):.3f}"' + (' actearly="true"' if P(.4) else '') + (f' actlimited="true" actrange="{-U(.1, 1):.3f} {U(.1, 1):.3f}"' if P(.4) else '')
        elif k == 'position': L += f' kp="{U(.1, 20):.3f}" kv="{U(0, 2):.3f}"' + (f' timeconst="{U(.01, .5):.3f}"' if P(.3) else '')
        elif k == 'intvelocity': L += f' kp="{U(.1, 20):.3f}" actrange="{-U(.1, 1):.3f} {U(.1, 1):.3f}"'
        elif k == 'damper': L = f' kv="{U(.1, 3):.3f}" ctrlrange="0 {U(.1, 1):.3f}"'
        elif k == 'cylinder': L += f' area="{U(.1, 2):.3f}" timeconst="{U(.05, 1):.3f}" bias="{f(U(-1, 0, 3))}"'
        elif k == 'muscle':
            if tr in ('site', 'ball'): continue
            L += f' lengthrange="{U(-1, .1):.3f} {U(.3, 2):.3f}" force="{U(1, 20):.2f}"'
        act += f'<{k} name="a{na}" {T}{L}/>'; na += 1
    eq = ''
    for e in range(int(rng.integers(0, 3))):
        k = str(rng.choice(['connect', 'weld', 'joint', 'tendon', 'site'])); so = f' solref="{U(.01, .1):.3f} {U(.5, 1.5):.2f}"' if P(.4) else ''
        if k == 'joint' and len(scal) > 1: a, b = rng.choice(scal, 2, replace=False); eq += f'<joint joint1="{a}" joint2="{b}" polycoef="{f(U(-.5, .5, 5))}"{so}/>'
        elif k == 'tendon' and len(tn) > 1: a, b = rng.choice(tn, 2, replace=False); eq += f'<tendon tendon1="{a}" tendon2="{b}" polycoef="{f(U(-.5, .5, 5))}"{so}/>'
        elif k == 'connect' and n > 1: a, b = rng.permutation(n)[:2]; eq += f'<connect body1="b{a}" body2="b{b}" anchor="{f(U(-.2, .2, 3))}"{so}/>'
        elif k == 'weld' and n > 1: a, b = rng.permutation(n)[:2]; eq += f'<weld body1="b{a}" body2="b{b}" relpose="{f(U(-.2, .2, 3))} {f(unit(rng, 4))}" torquescale="{U(.2, 2):.2f}"{so}/>'
        elif k == 'site' and n > 1: a, b = rng.permutation(n)[:2]; eq += f'<{rng.choice(["connect", "weld"])} site1="s{a}" site2="s{b}"{so}/>'
    S = ''.join(f'<{t} joint="{j}"/>' for j in scal for t in ('jointpos', 'jointvel', 'jointactuatorfrc', 'jointlimitpos', 'jointlimitvel', 'jointlimitfrc') if not t.startswith('jointlimit') or f'name="{j}"' in wb and 'range="' in wb.split(f'name="{j}"')[1].split('/>')[0].replace('actuatorfrcrange', ''))
    S += ''.join(f'<ballquat joint="{j}"/><ballangvel joint="{j}"/>' for j in balls) + ''.join(f'<{t} tendon="{x}"/>' for x in tn for t in ('tendonpos', 'tendonvel', 'tendonactuatorfrc')) + ''.join(f'<{t} actuator="a{a}"/>' for a in range(na) for t in ('actuatorpos', 'actuatorvel', 'actuatorfrc'))
    for i in range(n):
        S += f'<force site="s{i}"/><torque site="s{i}"/><accelerometer site="s{i}"/><magnetometer site="s{i}"/><subtreecom body="b{i}"/><subtreelinvel body="b{i}"/><subtreeangmom body="b{i}"/>'; ob = rng.choice(['body', 'xbody', 'site']); nm = {'body': 'b', 'xbody': 'b', 'site': 's'}[ob]; ro = rng.choice(['body', 'xbody', 'site']); rf = f' reftype="{ro}" refname="{dict(body="b", xbody="b", site="s")[ro]}{rng.integers(n)}"' if P(.6) else ''
        S += ''.join(f'<{t} objtype="{ob}" objname="{nm}{i}"{rf}/>' for t in ('framepos', 'framequat', 'framexaxis', 'framelinvel', 'frameangvel')) + f'<framelinacc objtype="{ob}" objname="{nm}{i}"/><frameangacc objtype="{ob}" objname="{nm}{i}"/>'
    S += '<e_potential/><e_kinetic/><clock/>'
    fl = ' '.join(f'{x}="disable"' for x in FLAGS if P(.05)); integ = str(rng.choice(['Euler', 'implicitfast', 'RK4'])); op = f'timestep="0.002" integrator="{integ}" gravity="{f(r["gravity"])}" iterations="200" tolerance="1e-10" cone="elliptic"'
    if P(.3): op += f' density="{10**U(0, 3):.4g}" viscosity="{10**U(-3, 0):.4g}"' + (f' wind="{f(U(-2, 2, 3))}"' if P(.5) else '')
    return r, f'<mujoco><compiler angle="radian" autolimits="true" boundmass="0" balanceinertia="false"/><option {op}><flag {fl} energy="enable"/></option><worldbody>{wb}</worldbody><tendon>{ten}</tendon><equality>{eq}</equality><actuator>{act}</actuator><sensor>{S}</sensor></mujoco>'


def rel(a, b, floor=1.): a, b = np.asarray(a, float), np.asarray(b, float); return float(np.abs(a-b).max() / max(np.abs(b).max(), floor)) if a.size else 0.


def compare(seed, xml=None, r=None):
    if xml is None: r, xml = rich_xml(seed)
    m = mujoco.MjModel.from_xml_string(xml); rng = np.random.default_rng(seed + 5); d = mujoco.MjData(m); out = {}
    if not m.nv: return out
    d.qpos[:], d.qvel[:] = r['q'], r['v'] * .3; d.ctrl[:] = rng.normal(size=m.nu); d.act[:] = rng.uniform(-.3, .8, m.na); d.qfrc_applied[:] = r['f']; d.xfrc_applied[1:] = r['x']
    mw = mjw.put_model(m); dw = mjw.put_data(m, d); mjw.forward(mw, dw); mujoco.mj_forward(m, d)
    for k in ('ten_length', 'ten_velocity', 'actuator_length', 'actuator_velocity', 'actuator_force', 'act_dot', 'qfrc_actuator', 'qfrc_passive', 'qfrc_spring', 'qfrc_damper', 'qfrc_gravcomp', 'qfrc_fluid', 'qfrc_bias', 'qacc_smooth', 'qfrc_constraint', 'qacc', 'energy'):
        out[k] = rel(getattr(dw, k).numpy()[0].ravel(), np.ravel(getattr(d, k)))
    sd = dw.sensordata.numpy()[0]
    for i in range(m.nsensor): a, n = m.sensor_adr[i], m.sensor_dim[i]; k = 'sensor ' + mujoco.mjtSensor(m.sensor_type[i]).name[7:].lower(); out[k] = max(out.get(k, 0), rel(sd[a:a+n], d.sensordata[a:a+n], max(1., np.abs(d.qacc).max() if m.sensor_needstage[i] == 3 else 1.)))
    out['nefc'] = float(int(dw.nefc.numpy()[0]) != d.nefc)
    mw = mjw.put_model(m); dw = mjw.put_data(m, d); mjw.step(mw, dw); mujoco.mj_step(m, d)
    for k in ('qvel', 'qpos', 'act'): out['step ' + k] = rel(getattr(dw, k).numpy()[0], getattr(d, k))
    return out


if __name__ == '__main__':
    a, b, lim = int(sys.argv[1]), int(sys.argv[2]), 5e-3; hits = collections.defaultdict(list); skip = collections.Counter(); n = 0
    for seed in range(a, b):
        try: o = compare(seed)
        except Exception as e: skip[f'{type(e).__name__}: {str(e)[:110]}'] += 1; continue
        n += len(o)
        for k, v in o.items():
            if not v <= lim: hits[k].append((seed, float(v)))
    print(json.dumps(dict(n=n, hits=hits, skip=skip)))
