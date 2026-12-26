import numpy as np
import warp as wp

import newton


def acceleration(x, solver_type):
    """Two hinged links, held level x metres from the origin and released from rest."""
    m, l = 0.1, 0.1
    inertia = wp.mat33(m * l * l * np.diag([0.001, 1 / 12, 1 / 12]))
    builder = newton.ModelBuilder()
    links = [builder.add_link(mass=m, com=(l / 2, 0, 0), inertia=inertia) for _ in range(2)]
    joints = [
        builder.add_joint_revolute(-1, links[0], parent_xform=wp.transform((x, 0, 1)), axis=(0, 1, 0)),
        builder.add_joint_revolute(links[0], links[1], parent_xform=wp.transform((l, 0, 0)), axis=(0, 1, 0)),
    ]
    builder.add_articulation(joints)
    model = builder.finalize(device="cpu")
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver_type(model).step(state_0, state_1, model.control(), None, 1e-3)
    return state_1.joint_qd.numpy() / 1e-3


for x in (0, 10, 100, 1000):
    print(x, acceleration(x, newton.solvers.SolverFeatherstone), acceleration(x, newton.solvers.SolverSteel))
