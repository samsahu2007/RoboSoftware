class DifferentialDrive:
    def __init__(self, wheel_separation, wheel_radius):
        self.L = wheel_separation
        self.r = wheel_radius

    def body_to_wheel_speeds(self, v, omega):
        v_right = v + (self.L / 2) * omega
        v_left = v - (self.L / 2) * omega

        omega_right = v_right / self.r
        omega_left = v_left / self.r

        return omega_left, omega_right

    def wheel_to_body_speeds(self, omega_left, omega_right):
        v_left = omega_left * self.r
        v_right = omega_right * self.r

        v = (v_right + v_left) / 2
        omega = (v_right - v_left) / self.L

        return v, omega