import numpy as np

# 1.Cramer's Method
def cramers_method(A, b):
    det_A = np.linalg.det(A)
    if det_A == 0:
        return "No unique solution"

    n = len(b)
    x = np.zeros(n)

    for i in range(n):
        A_i = A.copy()
        A_i[:, i] = b
        x[i] = np.linalg.det(A_i) / det_A

    return x



# 2.Gaussian Elimination

def gaussian_elimination(A, b):
    n = len(b)
    A = A.astype(float)
    b = b.astype(float)

    for i in range(n):
        for j in range(i + 1, n):
            factor = A[j][i] / A[i][i]
            A[j] -= factor * A[i]
            b[j] -= factor * b[i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - np.dot(A[i][i+1:], x[i+1:])) / A[i][i]

    return x



# 3.Gauss–Jordan Method (FIXED)

def gauss_jordan(A, b):
    n = len(b)
    A = A.astype(float)
    b = b.astype(float)

    for i in range(n):
        pivot = A[i][i]
        A[i] = A[i] / pivot
        b[i] = b[i] / pivot

        for j in range(n):
            if j != i:
                factor = A[j][i]
                A[j] -= factor * A[i]
                b[j] -= factor * b[i]

    return b



# 4.Jacobi Iteration Method

def jacobi(A, b, iterations=25):
    n = len(b)
    x = np.zeros(n)

    for _ in range(iterations):
        x_new = np.zeros(n)
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]
        x = x_new

    return x



# 5.Gauss–Seidel Method

def gauss_seidel(A, b, iterations=25):
    n = len(b)
    x = np.zeros(n)

    for _ in range(iterations):
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x[i] = (b[i] - s) / A[i][i]

    return x


# 6.Relaxation Method

def relaxation(A, b, omega=1.1, iterations=25):
    n = len(b)
    x = np.zeros(n)

    for _ in range(iterations):
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x[i] = (1 - omega) * x[i] + omega * (b[i] - s) / A[i][i]

    return x



# MAIN PROGRAM
# (Diagonal dominant system)

A = np.array([
    [10, 1, 1],
    [2, 10, 1],
    [2, 3, 10]
], dtype=float)

b = np.array([12, 13, 15], dtype=float)

print("Cramer's Method:", cramers_method(A, b))
print("Gaussian Elimination:", gaussian_elimination(A, b))
print("Gauss–Jordan Method:", gauss_jordan(A, b))
print("Jacobi Method:", jacobi(A, b))
print("Gauss–Seidel Method:", gauss_seidel(A, b))
print("Relaxation Method:", relaxation(A, b))
