import ctypes
import os
import platform
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the compiled C shared library
lib_name = "kmeans.dll" if platform.system() == "Windows" else "./libkmeans.so"
lib = ctypes.CDLL(os.path.abspath(lib_name))

# 2. Define C function argument and return types
FLOAT_PTR = ctypes.POINTER(ctypes.c_float)
FLOAT_PTR_PTR = ctypes.POINTER(FLOAT_PTR)
INT_PTR = ctypes.POINTER(ctypes.c_int)

lib.k_means.argtypes = [
    FLOAT_PTR_PTR,  # float** pData
    ctypes.c_int,   # int N
    ctypes.c_int,   # int dims
    ctypes.c_int,   # int K
    ctypes.c_float, # float epsilon
    ctypes.c_int,   # int max_iterations
    FLOAT_PTR_PTR,  # float** centroids
    INT_PTR         # int* labels
]
lib.k_means.restype = ctypes.c_int


def run_c_kmeans(data: np.ndarray, k: int, epsilon: float = 1e-4, max_iter: int = 100):
    """Wraps the C k_means function for 2D NumPy float32 arrays."""
    data = np.ascontiguousarray(data, dtype=np.float32)
    n, dims = data.shape

    centroids = np.zeros((k, dims), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int32)

    # Create float** arrays of row pointers for C
    p_data = (FLOAT_PTR * n)(*[row.ctypes.data_as(FLOAT_PTR) for row in data])
    p_centroids = (FLOAT_PTR * k)(*[row.ctypes.data_as(FLOAT_PTR) for row in centroids])
    p_labels = labels.ctypes.data_as(INT_PTR)

    status = lib.k_means(p_data, n, dims, k, epsilon, max_iter, p_centroids, p_labels)
    return status, centroids, labels


def generate_blobs(n_per_cluster: int, centers: list, std: float = 0.7):
    """Generates synthetic Gaussian clusters."""
    rng = np.random.default_rng(42)
    points = [rng.normal(loc=c, scale=std, size=(n_per_cluster, len(c))) for c in centers]
    return np.vstack(points).astype(np.float32)


if __name__ == "__main__":
    # --- 2D EXPERIMENT ---
    centers_2d = [[2, 2], [8, 3], [5, 8]]
    data_2d = generate_blobs(100, centers_2d, std=0.8)
    status_2d, centroids_2d, labels_2d = run_c_kmeans(data_2d, k=3)
    print(f"2D K-Means status: {status_2d}")

    fig2d, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(data_2d[:, 0], data_2d[:, 1], color="gray", alpha=0.7)
    axes[0].set_title("2D Data: Before Clustering")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")

    axes[1].scatter(data_2d[:, 0], data_2d[:, 1], c=labels_2d, cmap="viridis", alpha=0.7)
    axes[1].scatter(centroids_2d[:, 0], centroids_2d[:, 1], c="red", marker="X", s=200, label="Centroids")
    axes[1].set_title("2D Data: After C K-Means Clustering")
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    axes[1].legend()

    # --- 3D EXPERIMENT ---
    centers_3d = [[1, 1, 1], [7, 7, 2], [2, 8, 8], [8, 2, 7]]
    data_3d = generate_blobs(80, centers_3d, std=0.8)
    status_3d, centroids_3d, labels_3d = run_c_kmeans(data_3d, k=4)
    print(f"3D K-Means status: {status_3d}")

    fig3d = plt.figure(figsize=(13, 6))

    ax1 = fig3d.add_subplot(121, projection="3d")
    ax1.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], color="gray", alpha=0.6)
    ax1.set_title("3D Data: Before Clustering")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig3d.add_subplot(122, projection="3d")
    ax2.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], c=labels_3d, cmap="viridis", alpha=0.6)
    ax2.scatter(centroids_3d[:, 0], centroids_3d[:, 1], centroids_3d[:, 2], c="red", marker="X", s=200, label="Centroids")
    ax2.set_title("3D Data: After C K-Means Clustering")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend()

    plt.tight_layout()
    plt.show()
