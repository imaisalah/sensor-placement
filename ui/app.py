import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from src.environment import SmartCityEnvironment
from src.algorithms.genetic import GeneticAlgorithm
from src.algorithms.differential import DifferentialEvolution
from src.algorithms.hybrid import HybridGADE
from src.visualization import (
    plot_sensor_placement, plot_coverage_heatmap,
    plot_environment, plot_convergence_curves
)

st.set_page_config(page_title="Smart City Sensor Placement", layout="wide")

st.title("Smart City IoT Sensor Placement")
st.markdown("Hybrid Evolutionary Strategies (GA + DE)")

with st.sidebar:
    st.header("Configuration")

    st.subheader("City Scenario")
    grid_size = st.selectbox("Grid Size", ["50x50", "100x100", "150x150"], index=1)
    rows, cols = map(int, grid_size.split('x'))

    building_density = st.slider("Building Density", 0.05, 0.40, 0.15, 0.05)
    num_hotspots = st.slider("Passenger Hotspots", 3, 15, 8)
    seed = st.number_input("Random Seed", value=42, step=1)

    st.subheader("Algorithm Parameters")
    algorithm = st.selectbox("Algorithm", ["GA", "DE", "Hybrid", "Compare All"])
    num_sensors = st.slider("Number of Sensors", 5, 25, 10)
    pop_size = st.slider("Population Size", 20, 80, 40, 10)
    gens = st.slider("Generations", 10, 100, 30, 10)

    st.subheader("Algorithm-Specific")
    F = st.slider("F (DE Mutation Factor)", 0.1, 1.0, 0.5, 0.1)
    CR = st.slider("CR (Crossover Rate)", 0.1, 1.0, 0.7, 0.1)

    run_button = st.button("Run Optimisation", type="primary", use_container_width=True)


@st.cache_data
def build_environment(rows, cols, building_density, num_hotspots, seed):
    env = SmartCityEnvironment(grid_shape=(rows, cols), seed=int(seed))
    env.generate_synthetic_scenario(building_density=building_density,
                                     num_hotspots=int(num_hotspots))
    return env


env = build_environment(rows, cols, building_density, num_hotspots, seed)

col_l, col_r = st.columns([1, 1])

with col_l:
    st.subheader("City Environment")
    fig_env = plot_environment(env)
    st.pyplot(fig_env)

with col_r:
    st.subheader("Stats")
    blocked = int(env.occupancy_layer.sum())
    total = env.grid_shape[0] * env.grid_shape[1]
    st.metric("Total Cells", f"{total:,}")
    st.metric("Blocked Cells", f"{blocked:,} ({100*blocked/total:.1f}%)")
    st.metric("Free Cells", f"{total - blocked:,}")
    st.metric("Max Passenger Density", f"{env.data_layer.max():.1f}")
    st.metric("Total Passenger Volume", f"{env.data_layer.sum():.0f}")


def run_algorithm(algo_name, env, pop_size, num_sensors, gens, F, CR):
    if algo_name == "GA":
        opt = GeneticAlgorithm(env, pop_size=pop_size, num_sensors=num_sensors,
                                gens=gens, crossover_rate=CR)
    elif algo_name == "DE":
        opt = DifferentialEvolution(env, pop_size=pop_size, num_sensors=num_sensors,
                                     gens=gens, F=F, CR=CR)
    else:
        opt = HybridGADE(env, pop_size=pop_size, num_sensors=num_sensors,
                         gens=gens, F=F, CR=CR)
    best_ind, best_fit = opt.evolve()
    return best_ind, best_fit, opt.history


if run_button:
    st.markdown("---")
    st.subheader("Results")

    if algorithm == "Compare All":
        progress = st.progress(0)
        results = {}
        histories = {}
        for i, alg in enumerate(["GA", "DE", "Hybrid"]):
            with st.spinner(f"Running {alg}..."):
                ind, fit, hist = run_algorithm(alg, env, pop_size, num_sensors,
                                                gens, F, CR)
                results[alg] = (ind, fit)
                histories[alg] = [hist]
            progress.progress((i + 1) / 3)

        cols_r = st.columns(3)
        for i, alg in enumerate(["GA", "DE", "Hybrid"]):
            ind, fit = results[alg]
            with cols_r[i]:
                st.markdown(f"### {alg}")
                st.metric("Coverage", f"{fit['coverage']} cells")
                st.metric("Weight", f"{fit['weight']:.0f}")
                st.metric("Redundancy", f"{fit['redundancy']:.3f}")
                st.metric("Fitness", f"{fit['fitness']:.1f}")

        st.subheader("Convergence")
        fig_conv = plot_convergence_curves(histories, metric='best_fitness')
        st.pyplot(fig_conv)

        st.subheader("Sensor Placements")
        cols_p = st.columns(3)
        for i, alg in enumerate(["GA", "DE", "Hybrid"]):
            with cols_p[i]:
                st.markdown(f"**{alg}**")
                fig_sp = plot_sensor_placement(env, results[alg][0],
                                                title=f"{alg} Placement")
                st.pyplot(fig_sp)

        df_compare = pd.DataFrame([
            {'Algorithm': alg,
             'Coverage': r[1]['coverage'],
             'Weight': r[1]['weight'],
             'Redundancy': r[1]['redundancy'],
             'Fitness': r[1]['fitness']}
            for alg, r in results.items()
        ])
        st.subheader("Comparison Table")
        st.dataframe(df_compare, use_container_width=True)

    else:
        with st.spinner(f"Running {algorithm}..."):
            best_ind, best_fit, history = run_algorithm(algorithm, env,
                                                         pop_size, num_sensors,
                                                         gens, F, CR)

        cols_m = st.columns(4)
        cols_m[0].metric("Coverage (cells)", f"{best_fit['coverage']:,}")
        cols_m[1].metric("Passenger Weight", f"{best_fit['weight']:.0f}")
        cols_m[2].metric("Redundancy", f"{best_fit['redundancy']:.3f}")
        cols_m[3].metric("Fitness", f"{best_fit['fitness']:.1f}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Sensor Placement")
            fig_sp = plot_sensor_placement(env, best_ind,
                                            title=f"{algorithm} Placement")
            st.pyplot(fig_sp)

        with col_b:
            st.subheader("Coverage Heatmap")
            fig_hm = plot_coverage_heatmap(env, best_ind)
            st.pyplot(fig_hm)

        st.subheader("Convergence")
        fig_conv = plot_convergence_curves({algorithm: [history]},
                                            metric='best_fitness')
        st.pyplot(fig_conv)

        st.subheader("Sensor Coordinates")
        df_sensors = pd.DataFrame(best_ind, columns=['Row', 'Column'])
        df_sensors.index = [f"Sensor {i+1}" for i in range(len(df_sensors))]
        st.dataframe(df_sensors, use_container_width=True)

else:
    st.info("Configure parameters in the sidebar and click Run Optimisation")
