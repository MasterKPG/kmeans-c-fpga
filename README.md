# K-Means in C

An implementation of the K-Means clustering algorithm in C, written as an educational project. A Python script calls the C function through `ctypes` and plots the results with Matplotlib.

## Results

Three clusters in 2D (100 points each):

![2D data before and after clustering](plot_2D.png)

Four clusters in 3D (80 points each):

![3D data before and after clustering](plot_3D.png)

## How it works

The `k_means` function in `k_means.c`:

1. Picks K distinct points from the data as the starting centroids.
2. Assigns each point to the nearest centroid by Euclidean distance.
3. Moves each centroid to the mean of its points. An empty cluster gets a random point instead.
4. Repeats steps 2 and 3 until the total centroid movement is at most `epsilon`, or until `max_iterations` is reached.

It returns `0` if it converged and `1` if it hit the iteration limit. It writes the centroids and one cluster label per point into arrays provided by the caller.

## Build and run

You need GCC, Python 3, NumPy and Matplotlib.

```
pip install numpy matplotlib
```

On Windows:

```
gcc -shared -o kmeans.dll k_means.c
python main.py
```

On Linux:

```
gcc -shared -fPIC -o libkmeans.so k_means.c -lm
python main.py
```

The 32-bit or 64-bit build of the library must match your Python.

`k_means.c` also has a `main` function with a six-point example, which runs without Python:

```
gcc -o k_means k_means.c -lm
./k_means
```

## Roadmap

- [x] K-Means in C
- [x] Python wrapper and plots
- [ ] Optimize the C code to match the speed of scikit-learn
- [ ] Implement K-Means in VHDL
- [ ] Run it on a DE10-Lite board and compare speeds
