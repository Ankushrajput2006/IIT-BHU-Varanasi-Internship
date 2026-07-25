import networkx as nx
import numpy as np
import scipy.linalg
import scipy.sparse.linalg
from collections import defaultdict

def load_graph():
    # Sample graph: Karate club
    return nx.karate_club_graph()

# -------------------------------
# 1. Katz Index
# -------------------------------
def katz_index(G, beta=0.005, max_iter=5):
    A = nx.to_numpy_array(G)
    I = np.identity(len(A))
    katz = np.linalg.inv(I - beta * A) - I
    return katz

# -------------------------------
# 2. Random Walk with Restart (RWR)
# -------------------------------
def rwr(G, restart_prob=0.85, max_iter=100):
    A = nx.to_numpy_array(G)
    n = A.shape[0]
    P = A / A.sum(axis=1, keepdims=True)
    rwr_matrix = np.zeros((n, n))
    for i in range(n):
        r = np.zeros(n)
        r[i] = 1
        prev = np.zeros(n)
        for _ in range(max_iter):
            r = (1 - restart_prob) * np.matmul(P.T, r) + restart_prob * np.eye(n)[i]
            if np.allclose(r, prev): break
            prev = r.copy()
        rwr_matrix[i] = r
    return rwr_matrix

# -------------------------------
# 3. Shortest Path (Inverse Length)
# -------------------------------
def shortest_path_similarity(G):
    sp = dict(nx.all_pairs_shortest_path_length(G))
    n = len(G)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j and j in sp[i]:
                sim[i][j] = 1 / sp[i][j]
    return sim

# -------------------------------
# 4. Leicht–Holme–Newman (LHN) Index
# -------------------------------
def lhn_index(G):
    A = nx.to_numpy_array(G)
    deg = A.sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = np.outer(deg, deg)
        sim = np.dot(A, A) / denom
        sim[np.isnan(sim)] = 0
    return sim

# -------------------------------
# 5. Cos+ (Pseudo-inverse of Laplacian)
# -------------------------------
def cos_plus(G):
    L = nx.laplacian_matrix(G).toarray()
    L_plus = scipy.linalg.pinvh(L)
    norms = np.linalg.norm(L_plus, axis=1)
    cos_sim = np.dot(L_plus, L_plus.T) / np.outer(norms, norms)
    np.fill_diagonal(cos_sim, 0)
    return cos_sim

# -------------------------------
# 6. Average Commute Time (ACT)
# -------------------------------
def average_commute_time(G):
    L = nx.laplacian_matrix(G).toarray()
    L_plus = scipy.linalg.pinvh(L)
    diag = np.diag(L_plus)
    n = len(G)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            sim[i][j] = diag[i] + diag[j] - 2 * L_plus[i][j]
    return sim

# -------------------------------
# 7. Normalized ACT
# -------------------------------
def normalized_act(G):
    act = average_commute_time(G)
    return 1 / (act + 1e-5)

# -------------------------------
# 8. Matrix Forest Index (MF)
# -------------------------------
def matrix_forest_index(G, alpha=0.01):
    L = nx.laplacian_matrix(G).toarray()
    n = len(G)
    I = np.identity(n)
    mf = np.linalg.inv(I + alpha * L)
    return mf

# -------------------------------
# 9. SimRank
# -------------------------------
def simrank(G, C=0.8, max_iter=10):
    nodes = list(G.nodes())
    n = len(nodes)
    sim_prev = np.identity(n)
    sim = np.identity(n)
    node_index = {node: idx for idx, node in enumerate(nodes)}

    for _ in range(max_iter):
        for i in range(n):
            for j in range(n):
                if i == j:
                    sim[i][j] = 1.0
                else:
                    neighbors_i = list(G.neighbors(nodes[i]))
                    neighbors_j = list(G.neighbors(nodes[j]))
                    if len(neighbors_i) == 0 or len(neighbors_j) == 0:
                        sim[i][j] = 0.0
                    else:
                        s = sum(sim_prev[node_index[u]][node_index[v]]
                                for u in neighbors_i for v in neighbors_j)
                        sim[i][j] = (C * s) / (len(neighbors_i) * len(neighbors_j))
        sim_prev = sim.copy()
    return sim

# -------------------------------
# 10. Rooted PageRank
# -------------------------------
def rooted_pagerank(G, alpha=0.85):
    n = len(G)
    pagerank_matrix = np.zeros((n, n))
    for i in range(n):
        personalization = {node: 0 for node in G}
        personalization[i] = 1
        pr = nx.pagerank(G, alpha=alpha, personalization=personalization)
        for j in range(n):
            pagerank_matrix[i][j] = pr[j]
    return pagerank_matrix

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    G = load_graph()
    print("Katz Index:\n", katz_index(G))
    print("\nRWR:\n", rwr(G))
    print("\nShortest Path Similarity:\n", shortest_path_similarity(G))
    print("\nLHN Index:\n", lhn_index(G))
    print("\nCos+:\n", cos_plus(G))
    print("\nAverage Commute Time:\n", average_commute_time(G))
    print("\nNormalized ACT:\n", normalized_act(G))
    print("\nMatrix Forest Index:\n", matrix_forest_index(G))
    print("\nSimRank:\n", simrank(G))
    print("\nRooted PageRank:\n", rooted_pagerank(G))
