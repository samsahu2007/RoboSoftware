import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from DifferentialKinematics import DifferentialDrive

class DifferentialRobot:
    def __init__(self, L, r):
        self.drive = DifferentialDrive(L, r)
        self.lwheelV = 0.0
        self.rwheelV = 0.0
        self.comV = 0.0   #velocity of centre of mass which lies in middle
        self.u = np.zeros((3,1))
        self.hu = self.u
        self.axleLength = L
        self.wheelRadius = r

    def getWheelVelocities(self):
        return self.lwheelV, self.rwheelV

    def setWheelVelocities(self, lV, rV):
        self.lwheelV = lV
        self.rwheelV = rV

    def getComV(self):
        return self.comV

    def setComV(self, v):
        self.comV = v

    def getPose(self):
        return self.u

    def setPose(self, un):
        self.u = un
        self.hu = np.hstack((self.hu, self.u))

    def update(self, dt):
        v, omega = self.drive.wheel_to_body_speeds(
            self.left_wheel_speed,
            self.right_wheel_speed
        )

        x, y, theta = self.pose.flatten()

        self.pose[(0,0)] += v * np.cos(theta) * dt
        self.pose[(1,0)] += v * np.sin(theta) * dt
        self.pose[(2,0)] += omega * dt
    
    def plotRobo(self, color = 'k'):
        i = 0
        for i in range(len(self.hu[0,:])):
            x, y = self.hu[0,i], self.hu[1, i]
            circle = Circle((x, y), (self.axleLength)/2, fill=False, edgecolor=color, linestyle = '-')
            plt.gca().add_patch(circle)
    