import math

# Define f(x, y)
def f(x, y):
    return (
        x**4 + x*y + y**4  + 3 * (x**2) * (y**2)  + math.exp(2 * x - y)  + math.cos(x**2 + y**2)
    )


# Define gradient of f
def grad_f(x, y):
    """
    f_x = 4x^3 + y + 6xy^2 + 2 e^(2x - y) - 2x sin(x^2 + y^2)
    f_y = x + 4y^3 + 6x^2 y - e^(2x - y) - 2y sin(x^2 + y^2)
    """
    common_exp = math.exp(2 * x - y)
    common_sin = math.sin(x**2 + y**2)

    fx = 4 * x**3 + y + 6 * x * (y**2) + 2 * common_exp - 2 * x * common_sin
    fy = x + 4 * y**3 + 6 * (x**2) * y - common_exp - 2 * y * common_sin
    return fx, fy


# Gradient descent with alpha = 0.5, limited to 4 iterations
def gradient_descent_alpha_05(decimals=3, max_iter=4):

    alpha = 0.5
    x, y = 0.0, 0.0   # starting point
    x = round(x, decimals)
    y = round(y, decimals)

    history = [(0, x, y)]

    for n in range(1, max_iter + 1):
        fx, fy = grad_f(x, y)

        # Update step
        x_new = x - alpha * fx
        y_new = y - alpha * fy

        x_new = round(x_new, decimals)
        y_new = round(y_new, decimals)

        history.append((n, x_new, y_new))

        x, y = x_new, y_new

    return history


# Print full history
def print_history(history):
    print(" n\t   x_n\t   y_n")
    print("-" * 26)
    for (n, x, y) in history:
        print(f"{n:2d}\t{ x:7.3f}\t{ y:7.3f}")


# MAIN
if __name__ == "__main__":
    history = gradient_descent_alpha_05()
    print("=== GRADIENT DESCENT FOR α = 0.5 (first few iterations only) ===\n")
    print_history(history)
    print("\n-> Divergence observed: coordinates grow rapidly.\n")


