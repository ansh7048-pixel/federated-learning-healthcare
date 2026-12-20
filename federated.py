"""Academic practice project: FedAvg aggregation starter.
Hospitals train locally on synthetic data; only weights are shared.
"""

def fed_avg(client_weights, client_sizes):
    total = sum(client_sizes)
    aggregated = []
    for layer_index in range(len(client_weights[0])):
        weighted = sum(
            weights[layer_index] * (size / total)
            for weights, size in zip(client_weights, client_sizes)
        )
        aggregated.append(round(weighted, 4))
    return aggregated

if __name__ == "__main__":
    # Each list simulates one hospital's model weights (no patient data).
    hospitals = [[0.8, 1.2, -0.4], [0.6, 1.0, -0.2], [1.0, 1.4, -0.6]]
    sizes = [500, 300, 200]
    print("Global model weights:", fed_avg(hospitals, sizes))
