"""
calculus_engine.py
==================
Symbolic mathematics engine using SymPy.
Handles all calculus operations: limits, derivatives, integrals,
critical points, inflection points, and transformations.
"""

import sympy as sp
import numpy as np

# Define the symbolic variable used throughout all calculations
x = sp.Symbol('x')


def parse_function(func_str: str):
    """
    Parse a string like 'x**2 + sin(x)' into a SymPy expression.
    Returns (expr, error_message). If parsing succeeds, error_message is None.
    """
    # Allow common math names to be recognized
    local_dict = {
        'x': x,
        'sin': sp.sin, 'cos': sp.cos, 'tan': sp.tan,
        'asin': sp.asin, 'acos': sp.acos, 'atan': sp.atan,
        'sinh': sp.sinh, 'cosh': sp.cosh, 'tanh': sp.tanh,
        'exp': sp.exp, 'log': sp.log, 'ln': sp.log,
        'sqrt': sp.sqrt, 'Abs': sp.Abs, 'abs': sp.Abs,
        'pi': sp.pi, 'E': sp.E, 'e': sp.E,
    }
    try:
        expr = sp.sympify(func_str, locals=local_dict)
        # Make sure it is actually a sympy expression
        _ = sp.latex(expr)
        return expr, None
    except Exception as e:
        return None, f"Could not parse function: {e}"


# ──────────────────────────────────────────────
#  LIMITS
# ──────────────────────────────────────────────

def compute_limit(expr, point_str: str, direction: str = 'both'):
    """
    Compute the limit of expr as x → point.
    direction: 'both', 'left' (x→point⁻), 'right' (x→point⁺)
    Returns a dict with keys: limit, left, right, steps, error
    """
    result = {'limit': None, 'left': None, 'right': None, 'steps': [], 'error': None}
    try:
        # Parse the limit point (support 'oo', 'inf', '-oo')
        point_str = point_str.strip().replace('inf', 'oo').replace('infinity', 'oo')
        point = sp.sympify(point_str)

        lim_left  = sp.limit(expr, x, point, '-')
        lim_right = sp.limit(expr, x, point, '+')
        lim_both  = sp.limit(expr, x, point)

        result['left']  = lim_left
        result['right'] = lim_right
        result['limit'] = lim_both

        result['steps'] = [
            f"Function: f(x) = {expr}",
            f"Point: x → {point}",
            f"Left-hand limit  (x → {point}⁻) = {lim_left}",
            f"Right-hand limit (x → {point}⁺) = {lim_right}",
        ]
        if lim_left == lim_right:
            result['steps'].append(
                f"✔ Both one-sided limits agree → lim f(x) = {lim_both}"
            )
        else:
            result['steps'].append(
                "✘ One-sided limits differ → the two-sided limit does NOT exist."
            )
    except Exception as e:
        result['error'] = str(e)
    return result


# ──────────────────────────────────────────────
#  DERIVATIVES
# ──────────────────────────────────────────────

def compute_derivative(expr, order: int = 1):
    """
    Compute the nth derivative of expr with respect to x.
    Returns (derivative_expr, steps_list, error_string).
    """
    try:
        deriv = sp.diff(expr, x, order)
        deriv_simplified = sp.simplify(deriv)

        ordinal = {1: '1st', 2: '2nd', 3: '3rd'}.get(order, f'{order}th')
        primes = "'" * min(order, 3)
        order_str = f"({order})" if order > 3 else ""
        steps = [
            f"f(x) = {expr}",
            f"Computing the {ordinal} derivative ...",
            f"f{primes}{order_str}(x) = {deriv_simplified}",
        ]
        if order == 1:
            steps.append(
                "Interpretation: f'(x) gives the instantaneous rate of change (slope) at every x."
            )
        elif order == 2:
            steps.append(
                "Interpretation: f''(x) > 0 → concave up; f''(x) < 0 → concave down."
            )
        return deriv_simplified, steps, None
    except Exception as e:
        return None, [], str(e)


def compute_concavity(expr):
    """
    Analyse concavity and find inflection points.
    Returns a dict with keys: second_deriv, inflection_points, concave_up_intervals,
    concave_down_intervals, steps, error.
    """
    result = {
        'second_deriv': None,
        'inflection_points': [],
        'steps': [],
        'error': None,
    }
    try:
        f2 = sp.diff(expr, x, 2)
        f2s = sp.simplify(f2)
        result['second_deriv'] = f2s

        # Inflection points: f''(x) = 0 where sign changes
        candidates = sp.solve(f2s, x)
        inflections = []
        for cp in candidates:
            if cp.is_real:
                y_val = expr.subs(x, cp)
                inflections.append((cp, y_val))

        result['inflection_points'] = inflections
        result['steps'] = [
            f"f(x)  = {expr}",
            f"f''(x) = {f2s}",
            "Inflection point candidates (f''(x) = 0):",
        ] + [f"  x = {pt[0]}, y = {pt[1]}" for pt in inflections]
    except Exception as e:
        result['error'] = str(e)
    return result


# ──────────────────────────────────────────────
#  CRITICAL POINTS / EXTREMA
# ──────────────────────────────────────────────

def compute_extrema(expr):
    """
    Find local maxima and minima using the first/second derivative tests.
    Returns a dict with keys: critical_points, maxima, minima, saddle, steps, error.
    """
    result = {
        'critical_points': [],
        'maxima': [],
        'minima': [],
        'saddle': [],
        'steps': [],
        'error': None,
    }
    try:
        f1 = sp.diff(expr, x)
        f2 = sp.diff(expr, x, 2)

        candidates = sp.solve(f1, x)
        result['steps'] = [
            f"f(x)  = {expr}",
            f"f'(x) = {sp.simplify(f1)}",
            "Critical points where f'(x) = 0:",
        ]

        for cp in candidates:
            if not cp.is_real:
                continue
            y_val = expr.subs(x, cp)
            f2_val = f2.subs(x, cp)
            result['critical_points'].append((cp, y_val))

            if f2_val > 0:
                result['minima'].append((cp, y_val))
                result['steps'].append(
                    f"  x={cp}: f''={f2_val} > 0 → LOCAL MINIMUM  ({cp}, {y_val})"
                )
            elif f2_val < 0:
                result['maxima'].append((cp, y_val))
                result['steps'].append(
                    f"  x={cp}: f''={f2_val} < 0 → LOCAL MAXIMUM  ({cp}, {y_val})"
                )
            else:
                result['saddle'].append((cp, y_val))
                result['steps'].append(
                    f"  x={cp}: f''=0 → Second derivative test inconclusive (possible saddle/inflection)."
                )
    except Exception as e:
        result['error'] = str(e)
    return result


# ──────────────────────────────────────────────
#  INTEGRATION
# ──────────────────────────────────────────────

def compute_indefinite_integral(expr):
    """
    Compute the indefinite integral of expr.
    Returns (antiderivative_expr, steps, error).
    """
    try:
        antideriv = sp.integrate(expr, x)
        antideriv_simplified = sp.simplify(antideriv)
        steps = [
            f"f(x) = {expr}",
            f"∫ f(x) dx = {antideriv_simplified} + C",
            "Note: C is an arbitrary constant of integration.",
        ]
        return antideriv_simplified, steps, None
    except Exception as e:
        return None, [], str(e)


def compute_definite_integral(expr, a_str: str, b_str: str):
    """
    Compute the definite integral of expr from a to b.
    Returns a dict with keys: value, antideriv, steps, error.
    """
    result = {'value': None, 'antideriv': None, 'steps': [], 'error': None}
    try:
        a = sp.sympify(a_str)
        b = sp.sympify(b_str)
        antideriv = sp.integrate(expr, x)
        value = sp.integrate(expr, (x, a, b))
        value_simplified = sp.simplify(value)
        numeric_val = float(value_simplified.evalf()) if value_simplified.is_number else None

        result['antideriv'] = antideriv
        result['value'] = value_simplified
        result['steps'] = [
            f"f(x) = {expr}",
            f"Antiderivative: F(x) = {sp.simplify(antideriv)} + C",
            f"Definite integral from {a} to {b}:",
            f"  = F({b}) - F({a})",
            f"  = {value_simplified}",
        ]
        if numeric_val is not None:
            result['steps'].append(f"  ≈ {numeric_val:.6f}  (numeric)")
        result['a'] = a
        result['b'] = b
    except Exception as e:
        result['error'] = str(e)
    return result


# ──────────────────────────────────────────────
#  TRANSFORMATIONS
# ──────────────────────────────────────────────

def apply_transformation(expr, v_shift=0, h_shift=0, v_scale=1, h_scale=1):
    """
    Apply function transformations to expr:
      g(x) = v_scale * f(h_scale * (x - h_shift)) + v_shift
    Returns (transformed_expr, description_str).
    """
    try:
        inner = sp.Rational(h_scale) * (x - sp.sympify(h_shift))
        transformed = sp.sympify(v_scale) * expr.subs(x, inner) + sp.sympify(v_shift)
        transformed = sp.expand(transformed)

        desc_parts = []
        if v_shift != 0:
            direction = "up" if float(v_shift) > 0 else "down"
            desc_parts.append(f"Vertical shift {direction} by |{v_shift}|")
        if h_shift != 0:
            direction = "right" if float(h_shift) > 0 else "left"
            desc_parts.append(f"Horizontal shift {direction} by |{h_shift}|")
        if v_scale != 1:
            word = "stretch" if abs(float(v_scale)) > 1 else "compression"
            desc_parts.append(f"Vertical {word} by factor {v_scale}")
        if h_scale != 1:
            word = "compression" if abs(float(h_scale)) > 1 else "stretch"
            desc_parts.append(f"Horizontal {word} by factor 1/{h_scale}")
        if not desc_parts:
            desc_parts.append("No transformation applied (identity)")

        description = "; ".join(desc_parts)
        return transformed, description, None
    except Exception as e:
        return None, "", str(e)


# ──────────────────────────────────────────────
#  NUMERICAL EVALUATION HELPER
# ──────────────────────────────────────────────

def safe_lambdify(expr, x_vals: np.ndarray):
    """
    Convert a SymPy expression to a NumPy array of y-values.
    Returns (y_vals, error). Replaces infinities/NaN with np.nan.
    """
    try:
        f = sp.lambdify(x, expr, modules=['numpy'])
        y = f(x_vals)
        if np.isscalar(y):
            y = np.full_like(x_vals, y, dtype=float)
        y = np.where(np.isfinite(y), y, np.nan)
        return y, None
    except Exception as e:
        return None, str(e)
