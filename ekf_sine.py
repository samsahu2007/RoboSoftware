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
# Covariance for EKF simulation
#Q = np.diag([
#    0.1,  # variance of location on x-axis
#    0.1,  # variance of location on y-axis
#    np.deg2rad(1.0),  # variance of yaw angle
#    1.0  # variance of velocity
#]) ** 2  # predict state covariance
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

# def calc_Q(yaw):
#     B = np.array([[math.cos(yaw), 0],
#                   [math.sin(yaw), 0],
#                   [0, D_T_small]])
    
#     u = np.diag([SIGMA_D, SIGMA_W])**2

#     Q = B @ u @ B.T

#     return Q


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

    # add noise to input

    # ud = calc_input(xd)
    # ud = np.array([[u[0,0]*SCALE_ERROR], [u[1,0] + GYRO_BIAS]]) \
    #  + np.array([[SIGMA_D], [SIGMA_W]]) * np.random.randn(2, 1)
    # ud = u + np.array([[SIGMA_D], [SIGMA_Z]])  * np.random.randn(2, 1)

    # xd = motion_model(xd, ud)

    return z

def add_noise(u):
    ud = np.array([[u[0,0]*SCALE_ERROR], [u[1,0] + GYRO_BIAS]]) \
      + np.array([[SIGMA_D], [SIGMA_W]]) * np.random.randn(2, 1)
    # ud = u + np.array([[SIGMA_D], [SIGMA_Z]])  * np.random.randn(2, 1)

    return ud

# def motion_model(x, u):
#     F = np.array([[1.0, 0, 0],
#                   [0, 1.0, 0],
#                   [0, 0, 1.0]])

#     B = np.array([[math.cos(x[2, 0]), 0],
#                   [math.sin(x[2, 0]), 0],
#                   [0.0, D_T_small]])

#     x = F @ x + B @ u

#     return x


# def observation_model(x):
#     H = np.array([
#         [1, 0, 0],
#         [0, 1, 0]
#     ])

#     z = H @ x

#     return z


# def jacob_f(x, u):
#     """
#     Jacobian of Motion Model

#     motion model
#     x_{t+1} = x_t+v*dt*cos(yaw)
#     y_{t+1} = y_t+v*dt*sin(yaw)
#     yaw_{t+1} = yaw_t+omega*dt
#     v_{t+1} = v{t}
#     so
#     dx/dyaw = -v*dt*sin(yaw)
#     dx/dv = dt*cos(yaw)
#     dy/dyaw = v*dt*cos(yaw)
#     dy/dv = dt*sin(yaw)
#     """
#     yaw = x[2, 0]
#     d = u[0, 0]
#     jF = np.array([
#         [1.0, 0.0, -d * math.sin(yaw)],
#         [0.0, 1.0, d * math.cos(yaw)],
#         [0.0, 0.0, 1.0]])

#     return jF

# def jacob_h():
#     # Jacobian of Observation Model
#     jH = np.array([
#         [1, 0, 0],
#         [0, 1, 0]
#     ])

#     return jH

# def ekf_predict(xEst, PEst, u):
#     xPred = motion_model(xEst, u)
#     jF = jacob_f(xEst, u)
#     PPred = jF @ PEst @ jF.T + calc_Q(xEst[2,0])

#     return xPred, PPred

# def ekf_update(xPred, PPred, z, u):
#     #  Update
#     jH = jacob_h()
#     zPred = observation_model(xPred)
#     y = z - zPred
#     S = jH @ PPred @ jH.T + R
#     K = PPred @ jH.T @ np.linalg.inv(S)
#     xEst = xPred + K @ y
#     PEst = (np.eye(len(xEst)) - K @ jH) @ PPred
#     return xEst, PEst


# def pure_pursuit(current_pos, v = 0.1, LD = 1):
#     x, y, phi = np.asarray(current_pos).flatten()
#     d = math.sqrt(x**2 + y**2)
#     if d < 1e-6:
#         t = 0.0                      # arbitrary target: head toward (1, 0)
#     else:
#         c = (1 + d**2 - LD**2) / (2 * d)
#         c = max(-1.0, min(1.0, c))   # clamp when the lookahead circle misses the path
#         t = math.atan2(y, x) + math.acos(c)
    
#     tx, ty = math.cos(t), math.sin(t)
#     alpha = math.atan2(ty - y, tx - x) - phi
#     alpha = (alpha + math.pi) % (2 * math.pi) - math.pi   # wrap to [-pi, pi]
#     kappa = 2 * math.sin(alpha) / LD

#     return np.array([[v * D_T_small], [v * kappa]])     # [d, omega]


# import numpy as np
# from scipy.optimize import brentq

# def find_lookahead_point(xr, yr, current_t, Ld):

#     def f(t):
#         return (x(t) - xr)**2 + (y(t) - yr)**2 - Ld**2

#     def x(t):
#             return t
    
#     def y(t):
#         return A * np.sin(t)

#     # Search forward along the path

#     # Find closest point on the path to the robot.
#     t_min = max(0.0, xr - 1.0)
#     t_max = max(t_min + 0.1, xr + 1.0)

#     result = minimize_scalar(
#         lambda t: (x(t) - xr)**2 + (y(t) - yr)**2,
#         bounds=(t_min, t_max),
#         method='bounded'
#     )

#     t_closest = result.x

#     t_values = np.linspace(t_closest, t_closest + 5.0, 500)

#     f_values = np.array([f(t) for t in t_values])

#     print("\n--- LOOKAHEAD DEBUG ---")
#     print("Robot:", xr, yr)
#     print("Starting parameter:", current_t)
#     print("f(start):", f_values[0])
#     print("Minimum f:", np.min(f_values))
#     print("Maximum f:", np.max(f_values))

#     for i in range(len(t_values) - 1):

#         t1 = t_values[i]
#         t2 = t_values[i + 1]

#         if f(t1) * f(t2) < 0:
#             t_lookahead = brentq(f, t1, t2)

#             return np.array([
#                 x(t_lookahead),
#                 y(t_lookahead)
#             ]), t_lookahead

#     return None, None

# def pure_pursuit_following_sine(current_pos,  current_t, v = 0.1):
#     x, y, phi = np.asarray(current_pos).flatten()
    
#     target, t_lookahead = find_lookahead_point(
#         x, y, current_t, LD
#     )

#     if target is None:
#         return np.array([[0.0], [0.0]]), current_t

#     dx = target[0] - x
#     dy = target[1] - y

#     alpha = np.arctan2(dy, dx) - phi
#     alpha = (alpha + np.pi) % (2 * np.pi) - np.pi

#     kappa = 2 * np.sin(alpha) / LD

#     # print("Robot position:", x, y, "Current parameter:", current_t, "Lookahead parameter:", t_lookahead)

#     return np.array([[v*D_T_small], [v * kappa]]), t_lookahead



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
