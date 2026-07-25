import networkx as nx
import math
import random

# -----------------------------
# 1. Load dataset by name
# -----------------------------
def load_dataset(name):
    if name == "karate":
        return nx.karate_club_graph()
    elif name == "dolphins":
        return nx.read_gml("dolphins.gml")
    elif name == "football":
        return nx.read_gml("football.gml")
    elif name == "jazz":
        return nx.read_gml("jazz.gml")
    elif name == "celegans":
        return nx.read_gml("celegansneural.gml")
    elif name == "usair":
        return nx.read_gml("airports_USA.gml")
    elif name == "netscience":
        return nx.read_gml("netscience.gml")
    elif name == "macaque":
        return nx.read_edgelist("macaque_edgelist.txt")
    else:
        raise ValueError("Dataset not supported!")

# -----------------------------
# 2. Train-test split
# -----------------------------
def train_test_split(graph, test_fraction=0.3):
    edges = list(graph.edges())
    test_size = int(len(edges) * test_fraction)
    test_edges = random.sample(edges, test_size)
    graph_train = graph.copy()
    graph_train.remove_edges_from(test_edges)
    non_edges = list(nx.non_edges(graph_train))
    test_non_edges = random.sample(non_edges, len(test_edges))
    return graph_train, test_edges, test_non_edges

# -----------------------------
# 3. CAR score calculation
# -----------------------------
def calculate_car_score(graph, node_u, node_v):
    common_neighbors = set(nx.common_neighbors(graph, node_u, node_v))
    return sum(nx.subgraph(graph, list(graph.neighbors(z))).number_of_edges() for z in common_neighbors)

# -----------------------------
# 4. Compute all 17 similarity indices
# -----------------------------
def compute_similarity_indices(graph, node_u, node_v):
    neighbors_u = set(graph.neighbors(node_u))
    neighbors_v = set(graph.neighbors(node_v))
    common_neighbors = neighbors_u & neighbors_v
    num_common = len(common_neighbors)
    
    degree_u = graph.degree(node_u)
    degree_v = graph.degree(node_v)
    union_neighbors = neighbors_u | neighbors_v

    jaccard_coefficient = num_common / len(union_neighbors) if union_neighbors else 0
    preferential_attachment = degree_u * degree_v
    adamic_adar_index = sum(1 / math.log(graph.degree(z)) for z in common_neighbors if graph.degree(z) > 1)
    resource_allocation_index = sum(1 / graph.degree(z) for z in common_neighbors)
    salton_index = num_common / math.sqrt(degree_u * degree_v) if degree_u * degree_v else 0
    sorensen_index = 2 * num_common / (degree_u + degree_v) if (degree_u + degree_v) else 0

    car_score = calculate_car_score(graph, node_u, node_v)
    car_based_common_neighbors = num_common * car_score
    car_based_adamic_adar_index = adamic_adar_index * car_score 
    car_based_resource_allocation_index = resource_allocation_index * car_score
    car_based_preferential_attachment = preferential_attachment * car_score

    hub_promoted_index = num_common / min(degree_u, degree_v) if min(degree_u, degree_v) else 0
    hub_depressed_index = num_common / max(degree_u, degree_v) if max(degree_u, degree_v) else 0

    local_naive_bayes_common_neighbors = num_common * math.log((degree_u + 1) * (degree_v + 1))
    leicht_holme_newman_index = num_common / (degree_u * degree_v) if degree_u * degree_v else 0

    node_clustering_coefficient = (nx.clustering(graph, node_u) + nx.clustering(graph, node_v)) / 2
    link_clustering_coefficient = len(common_neighbors) / num_common if num_common else 0

    return {
        "Common Neighbors": num_common,
        "Jaccard Coefficient": jaccard_coefficient,
        "Preferential Attachment": preferential_attachment,
        "Adamic/Adar Index": adamic_adar_index,
        "Resource Allocation Index": resource_allocation_index,
        "Salton Index": salton_index,
        "Sorensen Index": sorensen_index,
        "CAR-based Common Neighbors": car_based_common_neighbors,
        "CAR-based Adamic/Adar Index": car_based_adamic_adar_index,
        "CAR-based Resource Allocation Index": car_based_resource_allocation_index,
        "CAR-based Preferential Attachment": car_based_preferential_attachment,
        "Hub Promoted Index": hub_promoted_index,
        "Hub Depressed Index": hub_depressed_index,
        "Local Naive Bayes-based CN": local_naive_bayes_common_neighbors,
        "Leicht–Holme–Newman Index": leicht_holme_newman_index,
        "Node Clustering Coefficient": node_clustering_coefficient,
        "Node and Link Clustering Coefficient": link_clustering_coefficient
    }

# -----------------------------
# 5. Main function
# -----------------------------
if __name__ == "__main__":
    # CHANGE THIS to load different datasets
    dataset_name = "karate"  # or: "dolphins", "football", "jazz", "celegans", etc.
    
    graph = load_dataset(dataset_name)
    graph_train, test_edges, test_non_edges = train_test_split(graph)

    print(f"\n Link Prediction Scores for Dataset: {dataset_name.upper()}\n")

    # Use 5 positive and 5 negative edges
    for u, v in test_edges[:5] + test_non_edges[:5]:
        print(f"Node pair: ({u}, {v})")
        scores = compute_similarity_indices(graph_train, u, v)
        for index_name, value in scores.items():
            print(f"{index_name}: {value:.4f}")
        print("-" * 40)
