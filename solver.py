from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import pinocchio as pin
from attrs import define
from numpy.linalg import inv

@define
class Node:
    pose: Pose


@define
class Edge:
    to_id: int
    from_id: int
    weight: Matrix6x6  # information matrix
    measurement: Pose


@define
class Solver
    nodes: dict[int, Node]
    edges: list[Edge]
   
    def solve():

        pass
