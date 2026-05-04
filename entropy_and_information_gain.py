import math
from collections import Counter

# DATASET

# This is the classic "Play Tennis" dataset used in decision tree examples.
# Each row describes weather conditions and whether tennis was played.
data = [
    {"Outlook": "Sunny", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak", "Play": "No"},
    {"Outlook": "Sunny", "Temperature": "Hot", "Humidity": "High", "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak", "Play": "No"},
    {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "Normal", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Hot", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong", "Play": "No"},
]



# ENTROPY FUNCTION

def entropy(subset, target="Play"):
    """Calculate entropy of a dataset for the given target column."""
    n = len(subset)

    if n == 0:
        return 0

    counts = Counter(row[target] for row in subset)

    # Entropy measures impurity:
    # - 0 means perfectly pure (all Yes or all No)
    # - higher values mean more mixed labels
    return -sum((count / n) * math.log2(count / n) for count in counts.values())



# INFORMATION GAIN FUNCTION

def information_gain(dataset, feature, target="Play"):
    """Calculate information gain of splitting on a given feature."""

    # Entropy before any split (baseline uncertainty)
    total_entropy = entropy(dataset, target)
    n = len(dataset)

    # Group rows according to feature values
    partitions = {}

    for row in dataset:
        value = row[feature]
        partitions.setdefault(value, []).append(row)

    # After splitting, we compute how "pure" each partition is
    weighted_entropy = sum(
        (len(subset) / n) * entropy(subset, target)
        for subset in partitions.values()
    )

    # Information gain = how much uncertainty we removed
    gain = total_entropy - weighted_entropy

    # WHY OUTLOOK WINS (CORE IDEA)

    # A feature is better if it produces partitions with LOWER entropy.
    #
    # Outlook typically becomes the best split because:
    #
    # 1. One of its partitions ("Overcast") is perfectly pure:
    #    - All examples in this group have Play = "Yes"
    #    - Entropy = 0 (no uncertainty at all)
    #
    # 2. The other partitions ("Sunny", "Rain") are still somewhat mixed,
    #    but noticeably less uncertain than the full dataset.
    #
    # 3. When computing weighted_entropy:
    #    - The pure "Overcast" group contributes 0
    #    - This significantly lowers the overall weighted entropy
    #
    # 4. Other features (Temperature, Humidity, Wind):
    #    - Do NOT create any completely pure subset
    #    - Their partitions remain more mixed
    #    - So their weighted entropy stays higher
    #
    # Result:
    # Outlook achieves the largest drop from total_entropy → weighted_entropy,
    # meaning it has the highest information gain.

    print(f"\nFeature: {feature}")
    print(f"Base entropy: {total_entropy:.4f}")

    for value, subset in partitions.items():
        counts = Counter(row[target] for row in subset)

        # This print helps reveal why Outlook is strong:
        # You will see that "Overcast" has only one class → entropy = 0
        print(
            f"{value:10s} ({len(subset):2d} rows) -> "
            f"{dict(counts)}, H = {entropy(subset):.4f}"
        )

    print(f"Weighted entropy: {weighted_entropy:.4f}")
    print(f"Information Gain: {gain:.4f}")

    return gain

# EVALUATE ALL FEATURES

features = ["Outlook", "Temperature", "Humidity", "Wind"]

print(f"Dataset entropy: {entropy(data):.4f}\n{'=' * 50}")

gains = {feature: information_gain(data, feature) for feature in features}



# CHOOSE THE BEST SPLIT

# The best feature is the one that reduces entropy the most.
# Outlook typically wins because it creates the purest subset ("Overcast").
best = max(gains, key=gains.get)

print(f"\n{'=' * 50}")
print(f"Best feature to split on: {best} (Gain = {gains[best]:.4f})")