import math

class TrigCalculator:
    """A comprehensive Trigonometric Calculator supporting standard functions,
    inverse functions, angle conversions, and right/oblique triangle solvers.
    """

    @staticmethod
    def to_radians(degrees: float) -> float:
        """Convert degrees to radians."""
        return math.radians(degrees)

    @staticmethod
    def to_degrees(radians: float) -> float:
        """Convert radians to degrees."""
        return math.degrees(radians)

    # Basic Trigonometric Functions (input in degrees by default unless specified)
    @classmethod
    def sin(cls, angle: float, in_degrees: bool = True) -> float:
        rad = cls.to_radians(angle) if in_degrees else angle
        return math.sin(rad)

    @classmethod
    def cos(cls, angle: float, in_degrees: bool = True) -> float:
        rad = cls.to_radians(angle) if in_degrees else angle
        return math.cos(rad)

    @classmethod
    def tan(cls, angle: float, in_degrees: bool = True) -> float:
        rad = cls.to_radians(angle) if in_degrees else angle
        # Check for undefined values near 90 or 270 degrees
        cos_val = math.cos(rad)
        if abs(cos_val) < 1e-15:
            raise ValueError("Tangent is undefined for this angle (vertical asymptote).")
        return math.tan(rad)

    @classmethod
    def csc(cls, angle: float, in_degrees: bool = True) -> float:
        s = cls.sin(angle, in_degrees)
        if abs(s) < 1e-15:
            raise ValueError("Cosecant is undefined (sine is zero).")
        return 1.0 / s

    @classmethod
    def sec(cls, angle: float, in_degrees: bool = True) -> float:
        c = cls.cos(angle, in_degrees)
        if abs(c) < 1e-15:
            raise ValueError("Secant is undefined (cosine is zero).")
        return 1.0 / c

    @classmethod
    def cot(cls, angle: float, in_degrees: bool = True) -> float:
        t = cls.tan(angle, in_degrees)
        if abs(t) < 1e-15:
            raise ValueError("Cotangent is undefined (tangent is zero or undefined).")
        return 1.0 / t

    # Inverse Trigonometric Functions (returns angle in degrees by default)
    @classmethod
    def arcsin(cls, value: float, return_degrees: bool = True) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("Arcsine input must be between -1 and 1.")
        rad = math.asin(value)
        return cls.to_degrees(rad) if return_degrees else rad

    @classmethod
    def arccos(cls, value: float, return_degrees: bool = True) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("Arccosine input must be between -1 and 1.")
        rad = math.acos(value)
        return cls.to_degrees(rad) if return_degrees else rad

    @classmethod
    def arctan(cls, value: float, return_degrees: bool = True) -> float:
        rad = math.atan(value)
        return cls.to_degrees(rad) if return_degrees else rad

    # Right Triangle Solver (Given two sides, or one side and one acute angle)
    @classmethod
    def solve_right_triangle(cls, a=None, b=None, c=None, angle_A=None):
        """Solves a right-angled triangle where C is the right angle (90 degrees).
        Provide any 2 known values (sides a, b, c or angle A).
        Side c is the hypotenuse.
        """
        # Convert to float if not None
        a = float(a) if a is not None else None
        b = float(b) if b is not None else None
        c = float(c) if c is not None else None
        angle_A = float(angle_A) if angle_A is not None else None

        # Case 1: Two legs (a, b)
        if a is not None and b is not None:
            c = math.sqrt(a**2 + b**2)
            angle_A = cls.arctan(a / b)
            angle_B = 90.0 - angle_A
        # Case 2: Leg a and hypotenuse c
        elif a is not None and c is not None:
            if a >= c:
                raise ValueError("Leg 'a' cannot be greater than or equal to hypotenuse 'c'.")
            b = math.sqrt(c**2 - a**2)
            angle_A = cls.arcsin(a / c)
            angle_B = 90.0 - angle_A
        # Case 3: Leg b and hypotenuse c
        elif b is not None and c is not None:
            if b >= c:
                raise ValueError("Leg 'b' cannot be greater than or equal to hypotenuse 'c'.")
            a = math.sqrt(c**2 - b**2)
            angle_A = cls.arccos(b / c)
            angle_B = 90.0 - angle_A
        # Case 4: Leg a and angle A
        elif a is not None and angle_A is not None:
            angle_B = 90.0 - angle_A
            c = a / cls.sin(angle_A)
            b = math.sqrt(c**2 - a**2)
        # Case 5: Leg b and angle A
        elif b is not None and angle_A is not None:
            angle_B = 90.0 - angle_A
            c = b / cls.cos(angle_A)
            a = math.sqrt(c**2 - b**2)
        else:
            raise ValueError("Insufficient or invalid parameters provided for right triangle solver.")

        return {
            "a": a,
            "b": b,
            "c": c,
            "angle_A": angle_A,
            "angle_B": angle_B,
            "angle_C": 90.0
        }


if __name__ == "__main__":
    print("--- Trigonometric Calculator Demo ---")
    print(f"sin(30°) = {TrigCalculator.sin(30):.4f}")
    print(f"cos(60°) = {TrigCalculator.cos(60):.4f}")
    print(f"tan(45°) = {TrigCalculator.tan(45):.4f}")
    print(f"arcsin(0.5) = {TrigCalculator.arcsin(0.5):.2f}°")
    
    print("\n--- Right Triangle Solver Demo (a=3, b=4) ---")
    triangle = TrigCalculator.solve_right_triangle(a=3, b=4)
    for k, v in triangle.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")
