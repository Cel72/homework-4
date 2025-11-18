import csv
import numpy as np
from matplotlib import pyplot as plt
from scipy.cluster.hierarchy import dendrogram

def load_data(filepath):
    with open(filepath, mode = 'r') as file:
        country_list = []
        csvFile = csv.DictReader(file)
        for lines in csvFile:
            #print(lines)
            country_list.append(lines)
        # for country in country_list:
        #     del country['']
        return country_list
        #print(country_list)


def calc_features(row):
    x = np.array([row['Population'], row['Net migration'], row['GDP ($ per capita)'], row['Literacy (%)'], row['Phones (per 1000)'], row['Infant mortality (per 1000 births)']])
    x = x.astype('float64')
    return x
    print(x)
    print(x.dtype)
    #raise NotImplementedError


def hac(features):
    n = len(features)
    matrix = np.zeros((n, n))
    
    # Calculate the initial distances
    for i in range(n):
        for j in range(i + 1, n):  
            matrix[i, j] = matrix[j, i] = np.linalg.norm(features[i] - features[j])
    
    # Track clusters and merges
    clusters = {}
    for i in range(n):
        clusters[i] = [i]
    Z_matrix = np.zeros((n-1, 4))  
    
    # Mapping to keep track of cluster indices 
    index_mapping = {}
    for i in range(n):
        index_mapping[i] = i
    for iteration in range(n - 1):
        # Find the closest pair of clusters
        min_distance = np.inf
        # Initialize with pair 
        closest_pair = (np.inf, np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                if matrix[i, j] < min_distance:
                    min_distance = matrix[i, j]
                    closest_i = i
                    closest_j = j 
                elif matrix[i, j] == min_distance:
                    # Tie-breaking: choose the pair with the smallest indices
                    if i < closest_i or (i == closest_i and j < closest_j):
                        closest_i = i
                        closest_j = j 
                
        # Update Z_matrix 
        Z_matrix[iteration, :2] = sorted([index_mapping[closest_i], index_mapping[closest_j]])
        Z_matrix[iteration, 2] = min_distance
        Z_matrix[iteration, 3] = len(clusters[closest_i]) + len(clusters[closest_j])

        # Merge clusters and update the mapping 
        new_cluster_index = n + iteration  
        # new index for the merged cluster
        clusters[closest_i] = clusters[closest_i] + clusters[closest_j]
        del clusters[closest_j]  
        
        # Update index mapping for the newly formed cluster
        index_mapping[closest_i] = new_cluster_index
        del index_mapping[closest_j]

        # Recalculate distances for the new cluster using complete linkage
        for k in range(n):
            if k != closest_i and k in clusters:                
                distances = []
                for p1 in clusters[closest_i]: 
                    for p2 in clusters[k]:
                        distances.append(np.linalg.norm(features[p1] - features[p2]))

                matrix[closest_i, k] = max(distances)
                matrix[k, closest_i] = max(distances)
                
        # Invalidate the distances for the old cluster
        matrix[:, closest_j] = np.inf
        matrix[closest_j, :] = np.inf

    return Z_matrix

def fig_hac(Z, names):
    fig = plt.figure()
    dendrogram(Z, labels=names, leaf_rotation=90)
    plt.tight_layout()
    return fig
    #plt.show()
    #raise NotImplementedError
def normalize_features(features):
    
    # Calculate the mean and standard deviation 
    means = np.mean(features, axis=0)  
    stds = np.std(features, axis=0)    

    # Prevent division by zero
    stds[stds == 0] = 1

    # Normalize each feature across all countries
    normalized_features = []
    normalized_values = (features - means) / stds

    for i in range(normalized_values.shape[0]):
        normalized_features.append(normalized_values[i, :])

    return normalized_features


if __name__ == "__main__":
    data = load_data('countries.csv')
    country_names = [row['Country'] for row in data]
    #print(data[:2])

    features = [calc_features(row) for row in data]
    features_normalized = normalize_features(features)

    n = 50
    #Z_raw = hac(features[:n])
    #features_normalized = normalize_features(features)
    Z_normalized = hac(features_normalized[:n])
    # Z_normalized = hac(features_normalized)
    print(Z_normalized)
    #Z_raw = hac(features[:n])
    #fig = fig_hac(Z_raw, country_names[:n])
    #fig = fig_hac(Z_normalized, country_names[:n])

