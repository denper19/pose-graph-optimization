"""
An implementation of pose graph optimization with loop closures from scratch
"""

from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
import scipy.sparse as sp
from attrs import define
from numpy.linalg import inv
from sksparse.cholmod import cholesky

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
    new_state = state.copy()
    N = state.shape[1] // 4
    dx = dx.reshape(N, 6)  # (N, 6)

    for i in range(N):
        T_i = state[:, i * 4 : i * 4 + 4]  # (4,4)
        xi_i = dx[i]  # (6,)
        new_state[:, i * 4 : i * 4 + 4] = T_i @ pin.exp6(pin.Motion(xi_i)).homogeneous

    return new_state


def compute_cost(states, edges) -> float:

    error = 0
    for edge in edges:
        id1, id2 = edge.from_id, edge.to_id
        pose1 = states[:, id1 * 4 : id1 * 4 + 4]
        pose2 = states[:, id2 * 4 : id2 * 4 + 4]
        se3_err = compute_SE3_error(pose1, pose2, edge.measurement)
        error += se3_err.T @ edge.weight @ se3_err
    return error


def chordal_initialization(nodes, edges):
    """ """
    N = len(nodes)

    rr, cc = np.meshgrid(np.arange(3), np.arange(3), indexing="ij")
    I3 = np.eye(3)
    rows, cols, vals = [], [], []
    b = np.zeros((3 * N, 3))  # before the edge loop

    def add(r0, c0, blk):
        rows.append((r0 + rr).ravel())
        cols.append((c0 + cc).ravel())
        vals.append(blk.ravel())

    for edge in edges:
        i, j = edge.from_id, edge.to_id
        Z = edge.measurement[:3, :3]
        add(3 * i, 3 * i, I3)  # node i's degree +1
        add(3 * j, 3 * j, I3)  # node j's degree +1
        add(3 * i, 3 * j, -Z)  # coupling i→j
        add(3 * j, 3 * i, -Z.T)  # coupling j→i — the "reverse edge" is just

    add(0, 0, I3)
    b[0:3] = nodes[0].pose[:3, :3].T

    H = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * N, 3 * N),
    ).tocsc()

    X = cholesky(H)(b)

    rotations = np.empty((N, 3, 3))
    for k in range(N):
        M = X[3 * k : 3 * k + 3].T  # undo the transpose convention
        U, _, Vt = np.linalg.svd(M)
        rotations[k] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt

    rows, cols, vals = [], [], []
    g = np.zeros((3 * N, 1))

    for edge in edges:
        i, j = edge.from_id, edge.to_id
        c = (rotations[i] @ edge.measurement[:3, 3]).reshape(3, 1)
        add(3 * i, 3 * i, I3)
        add(3 * j, 3 * j, I3)
        add(3 * i, 3 * j, -I3)
        add(3 * j, 3 * i, -I3)
        g[3 * i : 3 * i + 3] -= c
        g[3 * j : 3 * j + 3] += c

    add(0, 0, I3)
    g[0:3] += nodes[0].pose[:3, 3].reshape(3, 1)

    Ht = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * N, 3 * N),
    ).tocsc()

    t = cholesky(Ht)(g).reshape(N, 3)

    state = np.zeros((4, 4 * N))
    for k in range(N):
        T = np.eye(4)
        T[:3, :3] = rotations[k]
        T[:3, 3] = t[k]
        state[:, 4 * k : 4 * k + 4] = T
    return state


def solve_LM(nodes: dict, edges: list) -> np.ndarray:
    """
    Solves PGO for nodes and edges in SE(3)
    """
    import time

    print("Started Optimization using LM")

    N = len(nodes)

    state = chordal_initialization(nodes, edges)
    # state = np.zeros(shape=(4, N * 4))

    # for i, node in nodes.items():
    #    state[:, 4 * i : 4 * i + 4] = node.pose

    rr, cc = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")

    iteration = 0
    converged = False
    scale = 1e-2
    curr_cost = np.inf

    # 1. ID contiguity — my top suspect on a new 5750-node file
    ids = sorted(nodes.keys())
    print("ids:", ids[0], "...", ids[-1], "count:", len(ids))
    assert ids == list(range(len(ids))), "IDs not contiguous — remap needed!"

    prev_possible_cost = np.inf
    # 3. PSD weights (once, after parsing)
    for k, e in enumerate(edges):
        w = np.linalg.eigvalsh(e.weight).min()
        if w < -1e-9:
            print(f"edge {k}: indefinite weight, min eig {w}")

    while not converged:

        rows, cols, vals = [], [], []

        def add(r0, c0, blk):
            rows.append((r0 + rr).ravel())
            cols.append((c0 + cc).ravel())
            vals.append(blk.ravel())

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

            add(6 * i, 6 * i, A.T @ edge.weight @ A)
            add(6 * i, 6 * j, A.T @ edge.weight @ B)
            add(6 * j, 6 * i, B.T @ edge.weight @ A)
            add(6 * j, 6 * j, B.T @ edge.weight @ B)

            b[i * 6 : i * 6 + 6] += A.T @ edge.weight @ error
            b[j * 6 : j * 6 + 6] += B.T @ edge.weight @ error

        add(0, 0, np.eye(6))  # fix/anchor first node
        # construct H
        H = sp.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(6 * N, 6 * N),
        ).tocsc()

        # 2. NaN/Inf in the assembled system (add right after H is built, iteration 0)
        # print("H finite:", np.isfinite(H.data).all(), "b finite:", np.isfinite(b).all())

        H = H + scale * sp.identity(6 * N, format="csc")

        from scipy.sparse.linalg import spsolve

        # del_x = spsolve(H, -b.ravel())
        factor = cholesky(H, beta=scale)
        del_x = factor(-b.ravel())

        update_size = np.linalg.norm(del_x)
        possible_cost = compute_cost(update_state(state, del_x), edges)

        if (prev_possible_cost - possible_cost) < 1e-3:
            break

        if possible_cost <= curr_cost:
            if abs(curr_cost - possible_cost) < 1e-3:
                converged = True  # no change in cost
            scale = max(0.25 * scale, 1e-8)
            state = update_state(state, del_x)
            curr_cost = possible_cost
            if update_size < 1e-3:
                converged = True
        else:
            scale *= 1.5
            if scale > 1e5:
                print("Failed to converge, scale too large")
                break

        prev_possible_cost = possible_cost
        dt = time.time() - start

        print(
            f"iteration: {iteration}, cost: {curr_cost}, update size: {update_size}, scale: {scale}, dt: {dt}"
        )

        iteration += 1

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

    print(f"Loaded file {filepath}")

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
                if second == 2 or first == 2:
                    print(info_mat)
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


g2o_file = "data/sphere_bignoise_vertex3.g2o"

node_map, edges = read_g2o_file(g2o_file)

print(f"Number of nodes: {len(node_map.keys())}")

state = solve_LM(node_map, edges)
_, poses = extract_results(state, debug=False)

fig = plt.figure()
ax = fig.add_subplot(projection="3d")

x = []
y = []
z = []

#for node in node_map.values():
#    x.append(node.pose[0, -1])
#    y.append(node.pose[1, -1])
#    z.append(node.pose[2, -1])
#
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
