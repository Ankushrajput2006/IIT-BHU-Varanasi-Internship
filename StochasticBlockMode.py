import networkx as nx
import numpy as np
import random
from itertools import combinations
from operator import itemgetter

# Step 1: Create a Stochastic Block Model graph
def generate_sbm():
    sizes = [10, 10]  # Two communities of 10 nodes each
    probs = [[0.6, 0.05], [0.05, 0.6]]  # High intra-community, low inter-community connection
    G = nx.stochastic_block_model(sizes, probs, seed=42)
    return G

# Step 2: Split into train and test edges
def train_test_split(G, test_frac=0.3, seed=42):
    random.seed(seed)
    edges = list(G.edges())
    num_test = int(len(edges) * test_frac)
    test_edges = random.sample(edges, num_test)
    train_graph = G.copy()
    train_graph.remove_edges_from(test_edges)
    return train_graph, test_edges

# Step 3: Common Neighbors score for link prediction
def common_neighbors_score(G, node_pairs):
    scores = []
    for u, v in node_pairs:
        if G.has_edge(u, v): continue  # Skip existing edges
        cn = len(list(nx.common_neighbors(G, u, v)))
        scores.append(((u, v), cn))
    return scores

# Step 4: Predict top links
def predict_links(G, num_predictions=20):
    non_edges = list(combinations(G.nodes(), 2))
    scores = common_neighbors_score(G, non_edges)
    scores = sorted(scores, key=itemgetter(1), reverse=True)
    return scores[:num_predictions]

# Step 5: Evaluate the predictions
def evaluate(predicted_edges, true_edges):
    predicted_set = set([edge for edge, score in predicted_edges])
    true_set = set(true_edges)
    correct = predicted_set & true_set
    precision = len(correct) / len(predicted_set)
    print(f"Precision: {precision:.2f} ({len(correct)} out of {len(predicted_set)})")

# ----- Main Flow -----
G = generate_sbm()
print("Original SBM graph created with", G.number_of_nodes(), "nodes and", G.number_of_edges(), "edges.")

train_G, test_edges = train_test_split(G, test_frac=0.3)
print("Train graph has", train_G.number_of_edges(), "edges. Test set has", len(test_edges), "edges.")

predicted = predict_links(train_G, num_predictions=len(test_edges))
evaluate(predicted, test_edges)
