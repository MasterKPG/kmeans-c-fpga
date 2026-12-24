#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>

float euclidean_dist(float*, float*, int);

float euclidean_dist(float* pA, float* pB, int dims){ // euclidean distance
    float squared_sum = 0;

    for (int i = 0; i < dims; i++){
        float diff = pA[i] - pB[i];

        squared_sum += diff * diff;
    }

    return sqrtf(squared_sum);
}


// returns float** centroids which is a vector of points (each point is an n-tuple)

int k_means(float** pData,      // Data array of vectors
            int N,              // Number of vectors in the data table
            int dims,           // Dimension of vectors
            int K,              // Number of clusters wanted
            float epsilon,      // Precision of how little the centroids move between iterations (stopping criteria) 
            int max_iterations, // Max iterations of centroids moving
            
            /*OUTPUTS*/ 
            float** centroids,  // K-array of vectors of centroids
            int* labels         // Vector specifying 
){

    int iterations = 0;
    int status = 1;
    float** sums = calloc(K, sizeof(float*)); // new centroids calculated as mean of older clusters
    int* counts = calloc(K, sizeof(float)); // array to count how many points in the cluster for the mean division
    
    for (int i = 0; i < K; i++){ // initialize sums to array of 0s
        sums[i] = calloc(dims, sizeof(float));
    }

    for (int i = 0; i < K; i++){ // Initializing the centroids with random vectors from the data table (and checking for duplicates)
        int idx;
        int duplicate;

        do {
            idx = rand() % N;
            duplicate = 0;

            for (int j = 0;  j < i; j++){
                if (memcmp(centroids[j], pData[idx], dims * sizeof(float)) == 0){
                    duplicate = 1;
                    break;
                }
            }
        } while (duplicate);

        memcpy(centroids[i], pData[idx], dims * sizeof(float));
    }


    while (iterations < max_iterations){
        for (int i = 0; i < N; i++){ // Calculate 
            float dist_min = euclidean_dist(pData[i], centroids[0], dims);
            int idx_min = 0;

            for (int j = 1; j < K; j++){
                float dist = euclidean_dist(pData[i], centroids[j], dims);

                if (dist < dist_min){
                    idx_min = j;
                    dist_min = dist;
                }
            }

            labels[i] = idx_min;
        }

        for (int k = 0; k < K; k++) {
            memset(sums[k], 0, dims * sizeof(float));
            counts[k] = 0;
        }

        for (int i = 0; i < N; i++){ // calculate the sums for the division
            int cluster_id = labels[i];
            for (int j = 0; j < dims; j++){
                sums[cluster_id][j] += pData[i][j];
            }
            counts[cluster_id] += 1;
        }

        for (int i = 0; i < K; i++){ // divide the sums array by the count of each cluster, need to check that the cluster has more than 0 points in it otherwise it's a NaN division
            if (counts[i] == 0){
                memcpy(sums[i], pData[rand() % N], dims * sizeof(float));
            } else {
                for (int j = 0; j < dims; j++){
                    sums[i][j] /= (float)counts[i];
                }
            }
        }

        float cvg_sum = 0.0f;
        for (int i = 0; i < K; i++){
            cvg_sum += euclidean_dist(centroids[i], sums[i], dims);
            memcpy(centroids[i], sums[i], dims * sizeof(float));
        }

        iterations++;

        if (cvg_sum <= epsilon){
            status = 0;
            break;
        }
        

    }

    for (int i = 0; i < K; i++) {
        free(sums[i]);
    }
    free(sums);
    free(counts);

    return status;

}


int main() {
    srand((unsigned int)time(NULL));

    int N = 6, dims = 2, K = 2;
    float raw_data[6][2] = {
        {1.0f, 1.2f}, {1.5f, 1.8f}, {1.2f, 0.9f}, // Cluster A
        {8.0f, 8.2f}, {8.5f, 7.9f}, {7.8f, 8.5f}  // Cluster B
    };

    float** pData = malloc(N * sizeof(float*));
    for (int i = 0; i < N; i++) {
        pData[i] = raw_data[i];
    }

    float** centroids = malloc(K * sizeof(float*));
    for (int i = 0; i < K; i++) {
        centroids[i] = calloc(dims, sizeof(float));
    }

    int* labels = calloc(N, sizeof(int));

    int status = k_means(pData, N, dims, K, 1e-4f, 100, centroids, labels);
    printf("Status: %d (0 = converged)\n", status);

    for (int k = 0; k < K; k++) {
        printf("Centroid %d: (%.2f, %.2f)\n", k, centroids[k][0], centroids[k][1]);
    }
    for (int i = 0; i < N; i++) {
        printf("Point (%.1f, %.1f) -> Cluster %d\n", pData[i][0], pData[i][1], labels[i]);
    }

    for (int i = 0; i < K; i++) free(centroids[i]);
    free(centroids);
    free(pData);
    free(labels);
    return 0;
}

