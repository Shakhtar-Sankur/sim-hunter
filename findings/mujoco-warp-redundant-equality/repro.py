"""MuJoCo Warp: a connect or weld between two sites that cannot move relative to each other corrupts force sensors.
Body a is fixed to the world and weighs 1 N, so its force sensor must read 1. Needs: pip install mujoco-warp"""
import mujoco, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw

XML = """<mujoco>
  <option gravity="0 0 -10"/>
  <worldbody>
    <body name="a" pos="0 0 1"><geom size=".02" mass=".1"/><site name="a"/></body>
    <body name="b" pos="0 0 {z}"><geom size=".02" mass=".1"/><site name="b"/></body>
    <body pos="1 0 0"><freejoint/><geom size=".1" mass="1"/></body>
  </worldbody>
  <equality><{eq} site1="a" site2="b"/></equality>
  <sensor><force site="a"/></sensor>
</mujoco>"""

print("mujoco", mujoco.__version__, " mujoco_warp", getattr(mjw, "__version__", "?"))
for eq in ("connect", "weld"):
    for z in (1, 1.001, 1.1):
        m = mujoco.MjModel.from_xml_string(XML.format(eq=eq, z=z)); d = mujoco.MjData(m)
        mw = mjw.put_model(m); dw = mjw.put_data(m, d)
        mjw.forward(mw, dw); mujoco.mj_forward(m, d)
        print(f"{eq:8} gap {z-1:.3f} m   rows {d.nefc} / {int(dw.nefc.numpy()[0])}   force z: MuJoCo {d.sensordata[2]:.4g}   MuJoCo Warp {dw.sensordata.numpy()[0][2]:.4g}")
