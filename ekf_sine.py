"""

Extended kalman filter (EKF) localization sample

author: Atsushi Sakai (@Atsushi_twi)

"""
import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

import math
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("QtAgg")
import numpy as np
from matplotlib.patches import Circle

from utils.plot import plot_covariance_ellipse
from scipy.optimize import brentq, minimize_scalar
from DifferentialRobot import DifferentialRobot

from navigation.pure_pursuit import pure_pursuit, pure_pursuit_following_sine
from navigation.ekf import ekf_predict, ekf_update
from robot.motion_model import motion_model, jacob_f
from sensors.observation_model import observation_model, jacob_h

np.random.seed(42)

SIGMA_D = 4e-5            # encoder noise per step [m]  (4% of 0.05)
SIGMA_W = np.deg2rad(1.0)  # gyro noise [rad/s]
SIGMA_Z = 0.02             # position measurement noise [m]

R = np.diag([SIGMA_Z**2, SIGMA_Z**2])

GYRO_BIAS   = np.deg2rad(0.5)   # constant bias [rad/s]
SCALE_ERROR = 1.03              # wheel radius error: distances read 3% long

DT = 0.1  # time tick [s]
D_T_small = 0.01
SIM_TIME = 200.0  # simulation time [s]

LD = 1
A = 1

show_animation = True

def calc_input(x, current_t,v=0.1):
    d = 0.05  # [m]
    yawrate = 0.1  # [rad/s]
    # u = np.array([[d], [yawrate]])
    # u = pure_pursuit(x, v)
    t = current_t
    u, t = pure_pursuit_following_sine(x, t,v)
    # print("Robot position:", x, "parameter:", t)
    return u, t


def observation(x):

    # add noise to gps x-y
    z = observation_model(x) + SIGMA_Z * np.random.randn(2, 1)

    return z

def add_noise(u):
    ud = np.array([[u[0,0]*SCALE_ERROR], [u[1,0] + GYRO_BIAS]]) \
      + np.array([[SIGMA_D], [SIGMA_W]]) * np.random.randn(2, 1)
    # ud = u + np.array([[SIGMA_D], [SIGMA_Z]])  * np.random.randn(2, 1)

    return ud

def main():
    print(__file__ + " start!!")

    time = 0.0
    step = 0

    # Define two robots-> one for DR ad one for EKF 
    RoboDR = DifferentialRobot(0.15, 0.02)
    RoboEKF = DifferentialRobot(0.15, 0.02)
    RoboDR.setWheelVelocities(0.1, 0.1)
    RoboEKF.setWheelVelocities(0.1, 0.1)
    RoboEKF.setComV(0.1)
    RoboDR.setComV(0.1)
    # State Vector [x y yaw v]'
    xTrueDR = np.zeros((3, 1))
    xTrueEKF = np.zeros((3, 1))
    current_t_TrueDR = 0
    current_t_TrueEKF = 0

    xDR = np.zeros((3, 1))
    xEst = np.zeros((3, 1))

    current_t_DR = 0
    current_t_EKF = 0

    PEst = np.eye(3)
    # history
    hxEst = xEst
    # hxTrue = xTrue
    hxDR = xDR
    hxTrueEKF = xTrueEKF
    hxTrueDR = xTrueDR
    hzTrue = np.zeros((2, 1))
    hzDR = np.zeros((2, 1))
    hzEst = np.zeros((2, 1))
    
    while SIM_TIME >= time:
        time += D_T_small
        step+=1

        # print("DR")
        uDR, current_t_DR = calc_input(xDR, current_t_DR)
        # print("EKF")
        uEKF, current_t_EKF = calc_input(xEst, current_t_EKF)

        xTrueDR = motion_model(xTrueDR, uDR)
        xTrueEKF = motion_model(xTrueEKF, uEKF)

        uDR_odom = add_noise(uDR)
        uEKF_odom = add_noise(uEKF)

        xDR = motion_model(xDR, uDR_odom)

        xEst, PEst = ekf_predict(xEst, PEst, uEKF_odom)
        if step%10 == 0:
            zEst = observation(xTrueEKF)
            xEst, PEst = ekf_update(xEst, PEst, zEst, uEKF_odom)

        if step%500 == 0:
            RoboDR.setPose(xTrueDR)
            RoboEKF.setPose(xTrueEKF)
        
        # store data history
        hxTrueDR = np.hstack((hxTrueDR, xTrueDR))
        hxTrueEKF = np.hstack((hxTrueEKF, xTrueEKF))
        hxEst = np.hstack((hxEst, xEst))
        hxDR = np.hstack((hxDR, xDR))
        # hzTrue = np.hstack((hzTrue, zTrue))
        # hzDR = np.hstack((hzDR, zDR))
        # hzEst = np.hstack((hzEst, zEst))

        if show_animation:
            plt.cla()
            # for stopping simulation with the esc key.
            plt.gcf().canvas.mpl_connect('key_release_event',
                    lambda event: [exit(0) if event.key == 'escape' else None])
            # plt.plot(hzTrue[0, :], hzTrue[1, :], ".g")
            # plt.plot(hzDR[0, :], hzDR[1, :], ".m")
            # plt.plot(hzEst[0, :], hzEst[1, :], ".c")

            # circle = Circle((0, 0), 1, fill=False, edgecolor="k", linestyle="--")
            # plt.gca().add_patch(circle)

            x = np.linspace(0, 2 * np.pi, 100)

            # 2. Compute the sine of each x-value
            y = np.sin(x)

            # 3. Create the plot
            plt.plot(x, y, "-m")

            plt.plot(hxTrueDR[0, :].flatten(),
                    hxTrueDR[1, :].flatten(), "-c")
            plt.plot(hxTrueEKF[0, :].flatten(),
                    hxTrueEKF[1, :].flatten(), "-b")

            
            RoboEKF.plotRobo('g')
            RoboDR.plotRobo('r')
            # plt.plot(hxDR[0, :].flatten(),
            #          hxDR[1, :].flatten(), "-k")
            # plt.plot(hxEst[0, :].flatten(),
            #          hxEst[1, :].flatten(), "-r")
            
            plot_covariance_ellipse(xEst[0, 0], xEst[1, 0], PEst)
            plt.axis("equal")
            plt.grid(True)
            plt.pause(0.001)


if __name__ == '__main__':
    main()
