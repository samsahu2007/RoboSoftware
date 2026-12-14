import numpy as np

def observation_model(x):
    H = np.array([
        [1, 0, 0],
        [0, 1, 0]
    ])

    z = H @ x

    return z

def jacob_h():
    # Jacobian of Observation Model
    jH = np.array([
        [1, 0, 0],
        [0, 1, 0]
    ])

    return jH
