import numpy as np
import math
from robot.motion_model import motion_model, jacob_f
from sensors import observation_model as o_m

def calc_Q(yaw, D_T_small=0.01, SIGMA_D=4e-5 , SIGMA_W = np.deg2rad(1.0) ):
    B = np.array([[math.cos(yaw), 0],
                  [math.sin(yaw), 0],
                  [0, D_T_small]])
    
    u = np.diag([SIGMA_D, SIGMA_W])**2

    Q = B @ u @ B.T

    return Q

def ekf_predict(xEst, PEst, u):
    xPred = motion_model(xEst, u)
    jF = jacob_f(xEst, u)
    PPred = jF @ PEst @ jF.T + calc_Q(xEst[2,0])

    return xPred, PPred

def ekf_update(xPred, PPred, z, u, SIGMA_Z = 0.02):
    #  Update
    R = np.diag([SIGMA_Z**2, SIGMA_Z**2])

    jH = o_m.jacob_h()
    zPred = o_m.observation_model(xPred)
    y = z - zPred
    S = jH @ PPred @ jH.T + R
    K = PPred @ jH.T @ np.linalg.inv(S)
    xEst = xPred + K @ y
    PEst = (np.eye(len(xEst)) - K @ jH) @ PPred
    return xEst, PEst
