import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt

# --------------------------------------------
# 1. Load a sample graph
# --------------------------------------------
G = nx.karate_club_graph()  # You can use any graph here

# --------------------------------------------
# 2. Create adjacency matrix
# --------------------------------------------
A = nx.to_numpy_array(G)
print("Adjacency matrix shape:", A.shape)

# --------------------------------------------
# 3. Compute cosine distances between rows (nodes)
# --------------------------------------------
def cosine_distance_matrix(A):
    norms = np.linalg.norm(A, axis=1)
    normalized = A / norms[:, None]
    similarity = np.dot(normalized, normalized.T)
    distance = 1 - similarity  # cosine distance
    return distance

cosine_dist = cosine_distance_matrix(A)
condensed_dist = squareform(cosine_dist, checks=False)

# --------------------------------------------
# 4. Perform hierarchical clustering
# --------------------------------------------
Z = linkage(condensed_dist, method='average')  # Linkage matrix
plt.figure(figsize=(10, 5))
dendrogram(Z, labels=range(len(G.nodes)))
plt.title("Hierarchical Dendrogram")
plt.xlabel("Nodes")
plt.ylabel("Distance")
plt.show()

# --------------------------------------------
# 5. Define Link Prediction Function (Hierarchical Model)
# --------------------------------------------
def hierarchical_score(Z, node_u, node_v):
    """
    Returns hierarchical distance-based similarity score between two nodes
    Lower distance in dendrogram = more similarity
    """
    n = len(G.nodes)
    clusters = {i: [i] for i in range(n)}
    for i, (c1, c2, dist, _) in enumerate(Z):
        c1 = int(c1)
        c2 = int(c2)
        new_cluster = clusters[c1] + clusters[c2]
        if node_u in new_cluster and node_v in new_cluster:
            return 1 / (dist + 1e-5)  # Avoid division by zero
        clusters[n + i] = new_cluster
    return 0

# --------------------------------------------
# 6. Predict Top-K links (non-existent edges)
# --------------------------------------------
def predict_links(G, Z, top_k=10):
    nodes = list(G.nodes)
    existing_edges = set(G.edges())
    predictions = []

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if (nodes[i], nodes[j]) not in existing_edges and (nodes[j], nodes[i]) not in existing_edges:
                score = hierarchical_score(Z, nodes[i], nodes[j])
                predictions.append(((nodes[i], nodes[j]), score))

    predictions.sort(key=lambda x: x[1], reverse=True)
    return predictions[:top_k]

# --------------------------------------------
# 7. Show Predicted Links
# --------------------------------------------
predicted_links = predict_links(G, Z, top_k=10)
print("Top-10 Predicted Links using Hierarchical Structure Model:")
for link, score in predicted_links:
    print(f"Link: {link}, Score: {score:.4f}")
