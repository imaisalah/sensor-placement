import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.environment import SmartCityEnvironment
from src.experiments import run_comparison, statistical_summary, run_scenario_analysis
from src.visualization import (
    plot_convergence_curves, plot_box_comparison,
    plot_sensor_placement, plot_coverage_heatmap,
    plot_environment, plot_scenario_comparison
)
from src.algorithms.genetic import GeneticAlgorithm
from src.algorithms.differential import DifferentialEvolution
from src.algorithms.hybrid import HybridGADE


RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)


def main(num_runs=10, gens=30, num_sensors=10, run_scenarios=True):
    print("Building environment...")
    env = SmartCityEnvironment(grid_shape=(100, 100), seed=42)
    env.generate_synthetic_scenario(building_density=0.15, num_hotspots=8)
    print(f"Grid: {env.grid_shape}, Blocked cells: {int(env.occupancy_layer.sum())}")

    fig = plot_environment(env, save_path=os.path.join(RESULTS_DIR, '01_environment.png'))
    plt.close(fig)

    print(f"\nRunning comparison: {num_runs} runs x {gens} generations")
    df, histories = run_comparison(env, num_runs=num_runs,
                                    pop_size=40, num_sensors=num_sensors,
                                    gens=gens, verbose=True)
    df.to_csv(os.path.join(RESULTS_DIR, 'comparison_results.csv'), index=False)

    print("\nStatistical summary:")
    summary = statistical_summary(df)
    print(summary)
    summary.to_csv(os.path.join(RESULTS_DIR, 'statistical_summary.csv'))

    fig = plot_convergence_curves(histories, metric='best_fitness',
                                   save_path=os.path.join(RESULTS_DIR, '02_convergence_fitness.png'))
    plt.close(fig)
    fig = plot_convergence_curves(histories, metric='best_coverage',
                                   save_path=os.path.join(RESULTS_DIR, '03_convergence_coverage.png'))
    plt.close(fig)
    fig = plot_box_comparison(df, save_path=os.path.join(RESULTS_DIR, '04_box_comparison.png'))
    plt.close(fig)

    for alg in ['GA', 'DE', 'Hybrid']:
        if alg == 'GA':
            opt = GeneticAlgorithm(env, pop_size=40, num_sensors=num_sensors, gens=gens)
        elif alg == 'DE':
            opt = DifferentialEvolution(env, pop_size=40, num_sensors=num_sensors, gens=gens)
        else:
            opt = HybridGADE(env, pop_size=40, num_sensors=num_sensors, gens=gens)

        best, _ = opt.evolve()
        fig = plot_sensor_placement(env, best, title=f"{alg} - Best Placement",
                                     save_path=os.path.join(RESULTS_DIR, f'05_placement_{alg}.png'))
        plt.close(fig)
        fig = plot_coverage_heatmap(env, best,
                                     save_path=os.path.join(RESULTS_DIR, f'06_redundancy_{alg}.png'))
        plt.close(fig)

    if run_scenarios:
        print("\nRunning multi-scenario analysis...")
        scenario_df = run_scenario_analysis(num_runs=3, gens=20)
        scenario_df.to_csv(os.path.join(RESULTS_DIR, 'scenario_results.csv'), index=False)
        fig = plot_scenario_comparison(scenario_df,
                                        save_path=os.path.join(RESULTS_DIR, '07_scenarios.png'))
        plt.close(fig)
        print(scenario_df.groupby(['scenario', 'algorithm'])[
            ['coverage', 'weight', 'fitness']].mean().round(2))

    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--gens', type=int, default=30)
    parser.add_argument('--sensors', type=int, default=10)
    parser.add_argument('--no-scenarios', action='store_true')
    args = parser.parse_args()

    main(num_runs=args.runs, gens=args.gens, num_sensors=args.sensors,
         run_scenarios=not args.no_scenarios)
