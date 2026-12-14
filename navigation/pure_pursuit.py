import math
import numpy as np
from scipy.optimize import brentq, minimize_scalar

def pure_pursuit(current_pos, v = 0.1, LD=1, D_T_small = 0.01):
    x, y, phi = np.asarray(current_pos).flatten()
    d = math.sqrt(x**2 + y**2)
    if d < 1e-6:
        t = 0.0                      # arbitrary target: head toward (1, 0)
    else:
        c = (1 + d**2 - LD**2) / (2 * d)
        c = max(-1.0, min(1.0, c))   # clamp when the lookahead circle misses the path
        t = math.atan2(y, x) + math.acos(c)
    
    tx, ty = math.cos(t), math.sin(t)
    alpha = math.atan2(ty - y, tx - x) - phi
    alpha = (alpha + math.pi) % (2 * math.pi) - math.pi   # wrap to [-pi, pi]
    kappa = 2 * math.sin(alpha) / LD

    return np.array([[v * D_T_small], [v * kappa]])     # [d, omega]

def pure_pursuit_following_sine(current_pos,  current_t, v = 0.1, LD = 1, D_T_small = 0.01):
    x, y, phi = np.asarray(current_pos).flatten()
    
    target, t_lookahead = find_lookahead_point(
        x, y, current_t, LD
    )

    if target is None:
        return np.array([[0.0], [0.0]]), current_t

    dx = target[0] - x
    dy = target[1] - y

    alpha = np.arctan2(dy, dx) - phi
    alpha = (alpha + np.pi) % (2 * np.pi) - np.pi

    kappa = 2 * np.sin(alpha) / LD

    # print("Robot position:", x, y, "Current parameter:", current_t, "Lookahead parameter:", t_lookahead)

    return np.array([[v*D_T_small], [v * kappa]]), t_lookahead

def find_lookahead_point(xr, yr, current_t, Ld, A=1):

    def f(t):
        return (x(t) - xr)**2 + (y(t) - yr)**2 - Ld**2

    def x(t):
            return t
    
    def y(t):
        return A * np.sin(t)

    # Search forward along the path

    # Find closest point on the path to the robot.
    t_min = max(0.0, xr - 1.0)
    t_max = max(t_min + 0.1, xr + 1.0)

    result = minimize_scalar(
        lambda t: (x(t) - xr)**2 + (y(t) - yr)**2,
        bounds=(t_min, t_max),
        method='bounded'
    )

    t_closest = result.x

    t_values = np.linspace(t_closest, t_closest + 5.0, 500)

    f_values = np.array([f(t) for t in t_values])

    print("\n--- LOOKAHEAD DEBUG ---")
    print("Robot:", xr, yr)
    print("Starting parameter:", current_t)
    print("f(start):", f_values[0])
    print("Minimum f:", np.min(f_values))
    print("Maximum f:", np.max(f_values))

    for i in range(len(t_values) - 1):

        t1 = t_values[i]
        t2 = t_values[i + 1]

        if f(t1) * f(t2) < 0:
            t_lookahead = brentq(f, t1, t2)

            return np.array([
                x(t_lookahead),
                y(t_lookahead)
            ]), t_lookahead

    return None, None
