from abc import ABC, abstractmethod

import numpy as np


def quat_to_mat(self):
    pass


def mat_to_quat(self):
    pass


def quat_to_axis_angle(self):
    pass


def axis_angle_to_quat(self):
    pass


class LieGroup(ABC):

    @abstractmethod
    def exp(self):
        pass

    @abstractmethod
    def log(self):
        pass

    @abstractmethod
    def to_vec(self):
        pass

    @abstractmethod
    def to_mat(self):
        pass

    @abstractmethod
    def left_jacobian(self):
        pass

    @abstractmethod
    def right_jacobian(self):
        pass


class SE3:

    pass


class SE2:

    pass
