"""
An implementation of pose graph optimization with loop closures from scratch

Uses noisy-g2o-sphere data from  L. Carlone, R. Tron, K. Daniilidis, and F. Dellaert. Initialization Techniques for 3D SLAM: a Survey on Rotation Estimation and its Use in Pose Graph Optimization. In IEEE Intl. Conf. on Robotics and Automation (ICRA), pages 4597-4604, 2015.

By Denver Pereira
"""

from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from attrs import define
from numpy.linalg import inv

Pose = Annotated[np.ndarray[tuple[int, int], np.dtype[np.float64]], "(4,4)"]
Matrix6x6 = Annotated[np.ndarray[tuple[int, int], np.dtype[np.float64]], "(6,6)"]
Vector6x1 = Annotated[np.ndarray[tuple[int, int], np.dtype[np.float64]], "(6,1)"]

# Type Alias
LieAlgebraR6 = Vector6x1
Matrix4x4 = Pose


@define
class Node:
    pose: Pose


@define
class Edge:
    to_id: int
    from_id: int
    weight: Matrix6x6  # information matrix
    measurement: Pose


def compute_SE3_error(pose1: Pose, pose2: Pose, measurement: Pose) -> LieAlgebraR6:
    """
    Computes the error between the what the nodes think the transform should be,
    and what the sensor reports. The output is a vector in se(3).
    """
    T_1_2 = measurement
    T_1 = pose1
    T_2 = pose2

    T = inv(T_1_2) @ inv(T_1) @ T_2

    error = pin.log6(T).vector.reshape(-1, 1)

    return error


def compute_SE3_jacobianA(error: LieAlgebraR6, measurement: Pose) -> Matrix6x6:
    """
    Computes the derivative of the error function e_1_2 w.r.t to node1
    """
    T_1_2 = measurement

    T = inv(T_1_2)  # 4x4 numpy array

    adjoint = pin.SE3(T[:3, :3], T[:3, 3]).toActionMatrix()  # (6,6) numpy array

    left_jacobian = pin.Jexp6(
        pin.Motion(-error.flatten())
    )  # shape (6,6) — Jacobian of exp at xi

    A = -inv(left_jacobian) @ adjoint

    return A


def compute_SE3_jacobianB(error: LieAlgebraR6) -> Matrix6x6:
    """
    Computes the derivative of the error function e_1_2 w.r.t to node2
    """
    right_jacobian = pin.Jexp6(pin.Motion(error.flatten()))

    B = inv(right_jacobian)

    return B


def update_state(state: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """
    Takes in a list of states which contains a series of 4x4 matrices, and an increment
    which is a series of vectors in se(3) and applies them to the states
    """
    N = state.shape[1] // 4
    dx = dx.reshape(N, 6)  # (N, 6)

    for i in range(N):
        T_i = state[:, i * 4 : i * 4 + 4]  # (4,4)
        xi_i = dx[i]  # (6,)
        state[:, i * 4 : i * 4 + 4] = T_i @ pin.exp6(pin.Motion(xi_i)).homogeneous

    return state


def compute_cost(states, edges) -> float:

    error = 0
    for edge in edges:
        id1, id2 = edge.from_id, edge.to_id
        pose1 = states[:, id1 * 4 : id1 * 4 + 4]
        pose2 = states[:, id2 * 4 : id2 * 4 + 4]
        se3_err = compute_SE3_error(pose1, pose2, edge.measurement)
        error += se3_err.T @ edge.weight @ se3_err
    return error


def solve_LM(nodes: dict, edges: list) -> np.ndarray:
    """
    Solves PGO for nodes and edges in SE(3)
    """
    import time

    print("Started Optimization using Gauss-Newton")

    N = len(nodes)

    state = np.zeros(shape=(4, N * 4))

    for i, node in nodes.items():
        state[:, 4 * i : 4 * i + 4] = node.pose

    converged = False

    scale = 1e-2
    curr_cost = np.inf

    while not converged:

        H = np.zeros(shape=(6 * N, 6 * N))
        b = np.zeros(shape=(6 * N, 1))

        start = time.time()

        for edge in edges:

            i = edge.from_id
            j = edge.to_id

            pose_i = state[:, i * 4 : i * 4 + 4]
            pose_j = state[:, j * 4 : j * 4 + 4]
            error = compute_SE3_error(pose_i, pose_j, edge.measurement)

            A = compute_SE3_jacobianA(error, edge.measurement)
            B = compute_SE3_jacobianB(error)

            H[i * 6 : i * 6 + 6, i * 6 : i * 6 + 6] += A.T @ edge.weight @ A
            H[i * 6 : i * 6 + 6, j * 6 : j * 6 + 6] += A.T @ edge.weight @ B
            H[j * 6 : j * 6 + 6, i * 6 : i * 6 + 6] += B.T @ edge.weight @ A
            H[j * 6 : j * 6 + 6, j * 6 : j * 6 + 6] += B.T @ edge.weight @ B

            b[i * 6 : i * 6 + 6] += A.T @ edge.weight @ error
            b[j * 6 : j * 6 + 6] += B.T @ edge.weight @ error

        H[0:6, 0:6] += np.eye(6)  # fix/anchor first node

        I = np.eye(6 * N)
        del_x = np.linalg.solve(H + scale * I, -b)
        update_size = np.linalg.norm(del_x)
        possible_cost = compute_cost(update_state(state, del_x), edges)
        if possible_cost < curr_cost:
            scale *= 0.5
            state = update_state(state, del_x)
            curr_cost = possible_cost
            if update_size < 1e-3:
                converged = True
        else:
            scale *= 1.5

        dt = time.time() - start

        print(f"Current norm of del_x: {update_size} and time taken: {dt}")

    return state


def solve_SE3(nodes: dict, edges: list) -> np.ndarray:
    """
    Solves PGO for nodes and edges in SE(3)
    """
    import time

    print("Started Optimization using Gauss-Newton")

    N = len(nodes)

    state = np.zeros(shape=(4, N * 4))

    for i, node in nodes.items():
        state[:, 4 * i : 4 * i + 4] = node.pose

    converged = False

    while not converged:

        H = np.zeros(shape=(6 * N, 6 * N))
        b = np.zeros(shape=(6 * N, 1))

        start = time.time()

        for edge in edges:

            i = edge.from_id
            j = edge.to_id

            pose_i = state[:, i * 4 : i * 4 + 4]
            pose_j = state[:, j * 4 : j * 4 + 4]
            error = compute_SE3_error(pose_i, pose_j, edge.measurement)

            A = compute_SE3_jacobianA(error, edge.measurement)
            B = compute_SE3_jacobianB(error)

            H[i * 6 : i * 6 + 6, i * 6 : i * 6 + 6] += A.T @ edge.weight @ A
            H[i * 6 : i * 6 + 6, j * 6 : j * 6 + 6] += A.T @ edge.weight @ B
            H[j * 6 : j * 6 + 6, i * 6 : i * 6 + 6] += B.T @ edge.weight @ A
            H[j * 6 : j * 6 + 6, j * 6 : j * 6 + 6] += B.T @ edge.weight @ B

            b[i * 6 : i * 6 + 6] += A.T @ edge.weight @ error
            b[j * 6 : j * 6 + 6] += B.T @ edge.weight @ error

        H[0:6, 0:6] += np.eye(6)  # fix/anchor first node

        del_x = np.linalg.solve(H, -b)

        state = update_state(state, del_x)

        dt = time.time() - start

        del_x_len = np.linalg.norm(del_x)
        print(f"Current norm of del_x: {del_x_len} and time taken: {dt}")
        if del_x_len < 1e-3:
            converged = True

    return state


def extract_results(state, debug=True):
    """
    state is a 4, 4*N matrix where each 4x4 matrix is a pose, but this is hard to interpret
    this function will extract the tran and rotation from each 4x4 matrix and return a list of trans, and rots
    """

    N = state.shape[-1] // 4
    translations = []
    rpys = []

    for i in range(N):
        mat = state[:, i * 4 : i * 4 + 4]
        rot = mat[0:3, 0:3]
        rpy = pin.rpy.matrixToRpy(rot)
        trn = mat[0:3, -1]
        rpys.append(rpy)
        if debug:
            print(f"===node {i} debug===\n")
            print(f"rot is: \n x:{rpy[0]}\n y:{rpy[1]}\n z:{rpy[2]}\n")
            print(f"translation is: \n x:{trn[0]}\n y:{trn[1]}\n z:{trn[2]}\n")
        translations.append(trn)
    return rpys, translations


def get_pose_from_text(text: list) -> Pose:
    """
    Converts a line from the file in the form `tx ty tz qx qy qz qw` to a pose
    """

    tx = float(text[0])
    ty = float(text[1])
    tz = float(text[2])

    qx = float(text[3])
    qy = float(text[4])
    qz = float(text[5])
    qw = float(text[6])

    trans = np.array([tx, ty, tz])

    rot = pin.Quaternion(qw, qx, qy, qz).toRotationMatrix()  # (3,3)

    pose = np.eye(4)
    pose[0:3, -1] = trans
    pose[0:3, 0:3] = rot

    return pose


def get_information_matrix(text: list[str]) -> np.ndarray:
    """
    text should contain exactly 21 numbers representing the upper triangular
    part of a 6x6 information matrix from a g2o EDGE_SE3:QUAT line.
    """
    if len(text) != 21:
        raise ValueError(f"Expected 21 values, got {len(text)}")

    values = np.array([float(x) for x in text], dtype=np.float64)

    info = np.zeros((6, 6), dtype=np.float64)

    idx = 0
    for row in range(6):
        for col in range(row, 6):
            info[row, col] = values[idx]
            info[col, row] = values[idx]  # symmetry
            idx += 1

    return info


def read_g2o_file(filepath: str):

    node_map = {}
    edges = []

    file = Path(filepath)

    if not file.exists():
        raise ValueError("[Err] File not found")

    with file.open() as f:

        for line in f:
            text = line.split()
            if not text:
                continue
            if text[0] == "VERTEX_SE3:QUAT":
                node_id = int(text[1])
                pose = get_pose_from_text(text=text[2:])
                node = Node(pose=pose)
                node_map[node_id] = node
            elif text[0] == "EDGE_SE3:QUAT":
                first = int(text[1])
                second = int(text[2])
                pose = get_pose_from_text(text=text[3:10])
                info_mat = get_information_matrix(text=text[10:31])
                edge = Edge(
                    from_id=first, to_id=second, measurement=pose, weight=info_mat
                )
                edges.append(edge)

    return node_map, edges


def rotz(deg: float) -> np.ndarray:
    theta = np.deg2rad(deg)

    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )

    T = np.eye(4)
    T[:3, :3] = R
    return T


def pose(tx=0.0, ty=0.0, tz=0.0, yaw_deg=0.0):
    theta = np.deg2rad(yaw_deg)

    R = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T


# nodes = {
#    0: Node(pose=pose(0, 0, 0, 0)),
#    1: Node(pose=pose(1, 0, 0, 0)),
#    2: Node(pose=pose(1, 0, 0, 90)),
# }
# T01 = pose(1, 0, 0, 0)
# T12 = pose(0, 0, 0, 90)
# W = np.eye(6)
# edges = [
#    Edge(from_id=0, to_id=1, measurement=T01, weight=W),
#    Edge(from_id=1, to_id=2, measurement=T12, weight=W),
# ]


#
# nodes = {
#    0: Node(pose=rotz(0)),
#    1: Node(pose=rotz(90)),
#    2: Node(pose=rotz(180)),
#    3: Node(pose=rotz(0)),
# }
#
# W = np.eye(6)
#
# edges = [
#    Edge(
#        from_id=0,
#        to_id=1,
#        measurement=rotz(90),
#        weight=W,
#    ),
#    Edge(
#        from_id=1,
#        to_id=2,
#        measurement=rotz(90),
#        weight=W,
#    ),
#    Edge(
#        from_id=2,
#        to_id=3,
#        measurement=rotz(180),
#        weight=W,
#    ),
#    Edge(
#        from_id=3,
#        to_id=0,
#        measurement=rotz(0),
#        weight=W,
#    ),
# ]
#
# state = solve_SE3(nodes, edges)
#
# extract_results(state)
#
g2o_file = "data/sphere_bignoise_vertex3.g2o"

node_map, edges = read_g2o_file(g2o_file)

print(f"Number of nodes: {len(node_map.keys())}")

state = solve_LM(node_map, edges)
_, poses = extract_results(state)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")

x = []
y = []
z = []

# for node in node_map.values():
#    x.append(node.pose[0, -1])
#    y.append(node.pose[1, -1])
#    z.append(node.pose[2, -1])
for pose in poses:
    x.append(pose[0])
    y.append(pose[1])
    z.append(pose[2])

ax.scatter(x, y, z)

# for edge in edges:
#    node1 = node_map[edge.from_id]
#    node2 = node_map[edge.to_id]
#    ax.plot([node1.tx, node2.tx], [node1.ty, node2.ty], [node1.tz, node2.tz], c="g")

ax.set_aspect("equal")

plt.show()

## def main():
##
##    pose1 = np.eye(4)
##    node1 = Node(pose=pose1)
##
##    pose2 = np.eye(4)
##    pose2[0, -1] = 1
##    node2 = Node(pose=pose2)
##
##    pose3 = np.eye(4)
##    pose3[0, -1] = 1
##    node3 = Node(pose=pose3)
##
##    nodes = {}
##    nodes[0] = node1
##    nodes[1] = node2
##    nodes[2] = node3
##
##    edge_pose1 = np.eye(4)
##    edge_pose1[0, -1] = 1
##    edge_weight1 = np.eye(6)
##    edge1 = Edge(from_id=0, to_id=1, measurement=edge_pose1, weight=edge_weight1)
##
##    edge_pose2 = np.eye(4)
##    edge_pose2[0, -1] = 1
##    edge_weight2 = np.eye(6)
##    edge2 = Edge(from_id=1, to_id=2, measurement=edge_pose2, weight=edge_weight2)
##
##    edges = [edge1, edge2]
##
##    state = solve_SE3(nodes, edges)
##
##    extract_results(state)
##
##
## if __name__ == "__main__":
##    main()
