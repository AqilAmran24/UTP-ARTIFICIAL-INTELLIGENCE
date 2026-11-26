"""
Genetic Algorithm for Delivery Route Optimisation
-------------------------------------------------
Finds a short route that starts at depot A, visits B-G exactly once each,
and returns to A, using the fictional distance matrix from the assignment.

Chromosome = an ordering (permutation) of the six delivery locations,
e.g. ['E', 'B', 'C', 'F', 'G', 'D']. Depot A is fixed at the start and end,
so it is not stored in the chromosome.
"""

import random

# ---------------------------------------------------------------
# 1. Dataset: symmetric distance matrix (km)
# ---------------------------------------------------------------
LOCATIONS = ["A", "B", "C", "D", "E", "F", "G"]
DISTANCE_MATRIX = [
    #  A  B  C  D  E  F  G
    [0, 4, 8, 6, 7, 9, 5],  # A
    [4, 0, 5, 7, 3, 8, 6],  # B
    [8, 5, 0, 4, 6, 3, 7],  # C
    [6, 7, 4, 0, 5, 6, 8],  # D
    [7, 3, 6, 5, 0, 4, 6],  # E
    [9, 8, 3, 6, 4, 0, 5],  # F
    [5, 6, 7, 8, 6, 5, 0],  # G
]
DEPOT = "A"
DELIVERY_STOPS = ["B", "C", "D", "E", "F", "G"]
INDEX = {name: i for i, name in enumerate(LOCATIONS)}

# ---------------------------------------------------------------
# 2. GA parameters
# ---------------------------------------------------------------
RANDOM_SEED = 42
POPULATION_SIZE = 30
GENERATIONS = 100          # at least 50 required
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.2
ELITE_COUNT = 2            # best routes copied unchanged each generation


def distance(a, b):
    """Distance in km between two locations."""
    return DISTANCE_MATRIX[INDEX[a]][INDEX[b]]


def route_distance(chromosome):
    """Total distance of A -> stops -> A, including the return to the depot."""
    full_route = [DEPOT] + chromosome + [DEPOT]
    return sum(distance(full_route[i], full_route[i + 1])
               for i in range(len(full_route) - 1))


def fitness(chromosome):
    """Higher fitness = shorter route, so we use the inverse of distance."""
    return 1 / route_distance(chromosome)


def create_initial_population(size):
    """Random valid routes: each is a shuffled copy of the delivery stops."""
    population = []
    for _ in range(size):
        route = DELIVERY_STOPS[:]
        random.shuffle(route)
        population.append(route)
    return population


def tournament_selection(population):
    """Pick TOURNAMENT_SIZE random routes and return the fittest (shortest)."""
    contestants = random.sample(population, TOURNAMENT_SIZE)
    return max(contestants, key=fitness)


def ordered_crossover(parent1, parent2):
    """
    Ordered Crossover (OX): copy a random slice from parent1, then fill the
    remaining positions with the missing stops in the order they appear in
    parent2. The child never repeats or misses a location.
    """
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    child = [None] * size
    child[start:end + 1] = parent1[start:end + 1]

    fill_genes = [stop for stop in parent2 if stop not in child]
    fill_index = 0
    for i in range(size):
        if child[i] is None:
            child[i] = fill_genes[fill_index]
            fill_index += 1
    return child


def swap_mutation(chromosome):
    """With probability MUTATION_RATE, swap two stops (route stays valid)."""
    route = chromosome[:]
    if random.random() < MUTATION_RATE:
        i, j = random.sample(range(len(route)), 2)
        route[i], route[j] = route[j], route[i]
    return route


def format_route(chromosome):
    return " -> ".join([DEPOT] + chromosome + [DEPOT])


def run_ga():
    random.seed(RANDOM_SEED)
    population = create_initial_population(POPULATION_SIZE)

    best_route = min(population, key=route_distance)
    print(f"Generation   0 | best distance = {route_distance(best_route)} km")

    for generation in range(1, GENERATIONS + 1):
        # Elitism: keep the best routes unchanged
        ranked = sorted(population, key=route_distance)
        next_population = [route[:] for route in ranked[:ELITE_COUNT]]

        # Fill the rest of the new population with children
        while len(next_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)
            if random.random() < CROSSOVER_RATE:
                child = ordered_crossover(parent1, parent2)
            else:
                child = parent1[:]
            child = swap_mutation(child)
            next_population.append(child)

        population = next_population
        generation_best = min(population, key=route_distance)
        if route_distance(generation_best) < route_distance(best_route):
            best_route = generation_best[:]

        if generation % 10 == 0 or generation == 1:
            print(f"Generation {generation:3d} | best distance = "
                  f"{route_distance(best_route)} km")

    print("\n===== RESULT =====")
    print(f"Random seed      : {RANDOM_SEED}")
    print(f"Population size  : {POPULATION_SIZE}")
    print(f"Generations      : {GENERATIONS}")
    print(f"Best route       : {format_route(best_route)}")
    print(f"Total distance   : {route_distance(best_route)} km")
    return best_route


if __name__ == "__main__":
    run_ga()
