import numpy as np
import pandas as pd
import time

from src.environment import SmartCityEnvironment
from src.algorithms.genetic import GeneticAlgorithm
from src.algorithms.differential import DifferentialEvolution
from src.algorithms.hybrid import HybridGADE


def run_single_experiment(algorithm_name, env, pop_size=40, num_sensors=10,
                          gens=50, seed=None):
    if seed is not None:
        np.random.seed(seed)

    start_time = time.time()

    if algorithm_name == 'GA':
        optimizer = GeneticAlgorithm(env, pop_size=pop_size,
                                      num_sensors=num_sensors, gens=gens)
    elif algorithm_name == 'DE':
        optimizer = DifferentialEvolution(env, pop_size=pop_size,
                                           num_sensors=num_sensors, gens=gens)
    elif algorithm_name == 'Hybrid':
        optimizer = HybridGADE(env, pop_size=pop_size,
                               num_sensors=num_sensors, gens=gens)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    best_individual, best_fitness_data = optimizer.evolve()
    runtime = time.time() - start_time

    return {
        'algorithm': algorithm_name,
        'best_individual': best_individual,
        'coverage': best_fitness_data['coverage'],
        'weight': best_fitness_data['weight'],
        'redundancy': best_fitness_data['redundancy'],
        'fitness': best_fitness_data['fitness'],
        'runtime': runtime,
        'history': optimizer.history,
    }


def run_comparison(env, algorithms=('GA', 'DE', 'Hybrid'), num_runs=10,
                   pop_size=40, num_sensors=10, gens=50, verbose=True):
    all_results = []
    all_histories = {alg: [] for alg in algorithms}

    for alg in algorithms:
        if verbose:
            print(f"\n{alg}: {num_runs} runs")

        for run_id in range(num_runs):
            seed = run_id * 100 + hash(alg) % 1000
            result = run_single_experiment(alg, env, pop_size=pop_size,
                                            num_sensors=num_sensors,
                                            gens=gens, seed=seed)
            result['run'] = run_id + 1
            all_histories[alg].append(result['history'])

            row = {k: v for k, v in result.items()
                   if k not in ('best_individual', 'history')}
            all_results.append(row)

            if verbose:
                print(f"  run {run_id+1}/{num_runs} | cov={result['coverage']:4d} | "
                      f"wt={result['weight']:8.1f} | red={result['redundancy']:.2f} | "
                      f"fit={result['fitness']:8.1f} | t={result['runtime']:.1f}s")

    df = pd.DataFrame(all_results)
    return df, all_histories


def statistical_summary(df):
    summary = df.groupby('algorithm').agg({
        'coverage': ['mean', 'std', 'min', 'max'],
        'weight': ['mean', 'std', 'min', 'max'],
        'redundancy': ['mean', 'std'],
        'fitness': ['mean', 'std', 'max'],
        'runtime': ['mean', 'std'],
    }).round(2)
    return summary


def run_scenario_analysis(num_runs=5, gens=30):
    # bngarab 3la 4 mdun mokhtelfa fel size we densities
    scenarios = [
        {'name': 'Small_Sparse', 'grid': (50, 50), 'sensors': 5,  'building_density': 0.1},
        {'name': 'Small_Dense',  'grid': (50, 50), 'sensors': 10, 'building_density': 0.25},
        {'name': 'Medium',       'grid': (100, 100), 'sensors': 10, 'building_density': 0.15},
        {'name': 'Large',        'grid': (150, 150), 'sensors': 15, 'building_density': 0.15},
    ]

    all_results = []

    for sc in scenarios:
        print(f"\n>>> {sc['name']} | {sc['grid']} | sensors={sc['sensors']} | "
              f"buildings={sc['building_density']}")

        env = SmartCityEnvironment(grid_shape=sc['grid'], seed=42)
        env.generate_synthetic_scenario(building_density=sc['building_density'],
                                         num_hotspots=8)

        df, _ = run_comparison(env, num_runs=num_runs,
                                num_sensors=sc['sensors'],
                                gens=gens, verbose=False)
        df['scenario'] = sc['name']
        df['grid_size'] = f"{sc['grid'][0]}x{sc['grid'][1]}"
        df['num_sensors'] = sc['sensors']
        all_results.append(df)

        print(df.groupby('algorithm')[['coverage', 'weight', 'fitness']].mean().round(2))

    return pd.concat(all_results, ignore_index=True)
