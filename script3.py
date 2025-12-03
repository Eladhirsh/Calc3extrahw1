import math
# f(x, y) and grad f(x, y)


def grad_f(x, y):
    """  Gradient of f: (f_x, f_y) """
    common_exp = math.exp(2 * x - y)
    common_sin = math.sin(x**2 + y**2)
    fx = 4 * x**3 + y + 6 * x * (y**2) + 2 * common_exp - 2 * x * common_sin
    fy = x + 4 * y**3 + 6 * (x**2) * y - common_exp - 2 * y * common_sin
    return fx, fy


# Varying-multiplier  that prints ALL iterations

def gradient_descent_varying_print_all(alpha, x0=0.0, y0=0.0, decimals=3, max_iter=3000):
    """  Varying-multiplier gradient descent:     (x_{n+1}, y_{n+1}) = (x_n, y_n) - (alpha / n) * ∇f(x_n,y_n)  """

    x = round(x0, decimals)
    y = round(y0, decimals)

    stabilized_iter = None

    print(f"\n=== Varying-Multiplier GD for alpha = {alpha} ===")
    print(" n\t   x_n\t   y_n")
    print("-" * 26)
    print(f" 0\t{ x:7.3f}\t{ y:7.3f}")

    prev_x, prev_y = x, y

    for n in range(1, max_iter + 1):
        fx, fy = grad_f(prev_x, prev_y)
        step = alpha / n

        x_new = prev_x - step * fx
        y_new = prev_y - step * fy

        x_new = round(x_new, decimals)
        y_new = round(y_new, decimals)

        print(f"{n:3d}\t{x_new:7.3f}\t{y_new:7.3f}")

        if stabilized_iter is None and x_new == prev_x and y_new == prev_y:
            stabilized_iter = n  # first time stabilized

        prev_x, prev_y = x_new, y_new

    if stabilized_iter:
        print(f"\n-> Stabilized at iteration {stabilized_iter} "
              f"at point ({prev_x:.3f}, {prev_y:.3f})\n")
    else:
        print("\n-> DID NOT STABILIZE within max_iter.\n")

    return stabilized_iter, prev_x, prev_y

# Run for alpha = 0.3, 0.4, 0.5

if __name__ == "__main__":
    for alpha in [0.3, 0.4, 0.5]:
        gradient_descent_varying_print_all(alpha)
