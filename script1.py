import math

# 1. Define f(x, y) and gradient f

def f(x, y):
    """ f(x, y) = x^4 + x*y + y^4 + 3x^2 y^2 + e^(2x - y) + cos(x^2 + y^2) """
    return (
        x**4 + x * y + y**4  + 3 * (x**2) * (y**2)  + math.exp(2 * x - y) + math.cos(x**2 + y**2)
    )


def grad_f(x, y):
    """
    Gradient of f: (f_x, f_y)

    f_x = 4x^3 + y + 6xy^2 + 2 e^(2x - y) - 2x sin(x^2 + y^2)
    f_y = x + 4y^3 + 6x^2 y - e^(2x - y) - 2y sin(x^2 + y^2)
    """
    common_exp = math.exp(2 * x - y)
    common_sin = math.sin(x**2 + y**2)

    fx = 4 * x**3 + y + 6 * x * (y**2) + 2 * common_exp - 2 * x * common_sin
    fy = x + 4 * y**3 + 6 * (x**2) * y - common_exp - 2 * y * common_sin
    return fx, fy



# 2. Fixed step-size gradient descent


def gradient_descent_fixed(alpha, x0=0.0, y0=0.0, decimals=3, max_iter=10000):
    """
    Gradient descent with fixed step size alpha.
    Rounds x, y to `decimals` after every step.
    Stops when (x_{n+1}, y_{n+1}) == (x_n, y_n) up to rounding.
    Returns (history, stabilized, n_stabilize)

    history = list of (n, x_n, y_n)
    """
    x = round(x0, decimals)
    y = round(y0, decimals)

    history = [(0, x, y)]
    stabilized = False
    n_stabilize = None

    for n in range(1, max_iter + 1):
        fx, fy = grad_f(x, y)
        # Gradient descent update
        x_new = x - alpha * fx
        y_new = y - alpha * fy
        # Round to required decimals
        x_new = round(x_new, decimals)
        y_new = round(y_new, decimals)
        history.append((n, x_new, y_new))
        # Check stabilization
        if x_new == x and y_new == y:
            stabilized = True
            n_stabilize = n
            break
        x, y = x_new, y_new
    return history, stabilized, n_stabilize

# 3 print results

def print_history(history, max_rows=100):
    """ Print up to `max_rows` iterations from history. history is a list of (n, x_n, y_n). """
    print(" n\t   x_n\t   y_n")
    print("-" * 26)
    for (n, x, y) in history[:max_rows]:
        print(f"{n:2d}\t{ x:7.3f}\t{ y:7.3f}")
    if len(history) > max_rows:
        print("...")
        n, x, y = history[-1]
        print(f"{n:2d}\t{ x:7.3f}\t{ y:7.3f} (last)")

# 4. Run for the alphas asked

if __name__ == "__main__":
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5]

    print("=== FIXED STEP-SIZE GRADIENT DESCENT ===")
    for alpha in alphas:
        print(f"\nAlpha = {alpha}")
        history, stabilized, n_stab = gradient_descent_fixed(alpha)
        print_history(history, max_rows=100)

        if stabilized:
            n_last, x_last, y_last = history[-1]
            print(f"\n-> Stabilized after {n_stab} iterations at "
                  f"(x, y) ≈ ({x_last:.3f}, {y_last:.3f})\n")
        else:
            print("\n-> Did NOT stabilize within max_iter "
                  "(you can still show some iterations where it oscillates or blows up).\n")

    print("\n=== VARYING-MULTIPLIER GRADIENT DESCENT (for non-stabilizing alphas) ===")
    for alpha in alphas:
        print(f"\nAlpha = {alpha} (varying multiplier)")
        history, stabilized, n_stab = gradient_descent_varying(alpha)
        print_history(history, max_rows=15)

        if stabilized:
            n_last, x_last, y_last = history[-1]
            print(f"\n-> Stabilized after {n_stab} iterations at "
                  f"(x, y) ≈ ({x_last:.3f}, {y_last:.3f})\n")
        else:
            print("\n-> Did NOT stabilize within max_iter.\n")


