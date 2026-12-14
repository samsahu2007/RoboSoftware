import numpy as np
import math

def motion_model(x, u, D_T_small=0.01):
    F = np.array([[1.0, 0, 0],
                  [0, 1.0, 0],
                  [0, 0, 1.0]])

    B = np.array([[math.cos(x[2, 0]), 0],
                  [math.sin(x[2, 0]), 0],
                  [0.0, D_T_small]])

    x = F @ x + B @ u

    return x

def jacob_f(x, u):
    """
    Jacobian of Motion Model

    motion model
    x_{t+1} = x_t+v*dt*cos(yaw)
    y_{t+1} = y_t+v*dt*sin(yaw)
    yaw_{t+1} = yaw_t+omega*dt
    v_{t+1} = v{t}
    so
    dx/dyaw = -v*dt*sin(yaw)
    dx/dv = dt*cos(yaw)
    dy/dyaw = v*dt*cos(yaw)
    dy/dv = dt*sin(yaw)
    """
    yaw = x[2, 0]
    d = u[0, 0]
    jF = np.array([
        [1.0, 0.0, -d * math.sin(yaw)],
        [0.0, 1.0, d * math.cos(yaw)],
        [0.0, 0.0, 1.0]])

    return jF
