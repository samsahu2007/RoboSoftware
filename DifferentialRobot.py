import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

class DifferentialRobot:
    def __init__(self, L, r):
        self.lwheelV = 0
        self.rwheelV = 0
        self.comV = 0   #velocity of centre of mass which lies in middle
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

    def plotRobo(self, color = 'k'):
        i = 0
        for i in range(len(self.hu[0,:])):
            x, y = self.hu[0,i], self.hu[1, i]
            circle = Circle((x, y), (self.axleLength)/2, fill=False, edgecolor=color, linestyle = '-')
            plt.gca().add_patch(circle)
    