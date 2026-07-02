import numpy as np


def evaluate_fitness(individual, env, sensor_range_m=200):
    r_limit = int(sensor_range_m / env.resolution)
    rows, cols = env.grid_shape

    coverage_count = np.zeros(env.grid_shape, dtype=int)
    total_weight = 0.0
    covered_cells = set()

    for s_r, s_c in individual:
        s_r, s_c = int(s_r), int(s_c)
        for dr in range(-r_limit, r_limit + 1):
            for dc in range(-r_limit, r_limit + 1):
                tr, tc = s_r + dr, s_c + dc
                if 0 <= tr < rows and 0 <= tc < cols:
                    if (dr ** 2 + dc ** 2) <= r_limit ** 2:
                        if env.check_los((s_r, s_c), (tr, tc)):
                            if (tr, tc) not in covered_cells:
                                covered_cells.add((tr, tc))
                                total_weight += env.data_layer[tr, tc]
                            coverage_count[tr, tc] += 1

    coverage = len(covered_cells)
    overlapped_cells = np.sum(coverage_count > 1)
    redundancy = overlapped_cells / max(1, coverage)

    fitness = coverage + 0.01 * total_weight - 50 * redundancy

    return {
        'coverage': coverage,
        'weight': total_weight,
        'redundancy': redundancy,
        'fitness': fitness
    }


def evaluate_population(population, env, sensor_range_m=200):
    return [evaluate_fitness(ind, env, sensor_range_m) for ind in population]


def repair_individual(individual, env):
    rows, cols = env.grid_shape
    repaired = []
    for s_r, s_c in individual:
        s_r = int(np.clip(s_r, 0, rows - 1))
        s_c = int(np.clip(s_c, 0, cols - 1))

        if env.occupancy_layer[s_r, s_c] == 1:
            attempts = 0
            while attempts < 50:
                nr = np.random.randint(0, rows)
                nc = np.random.randint(0, cols)
                if env.occupancy_layer[nr, nc] == 0:
                    s_r, s_c = nr, nc
                    break
                attempts += 1
        repaired.append([s_r, s_c])
    return np.array(repaired)
