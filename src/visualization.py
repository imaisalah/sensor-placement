import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


COLORS = {'GA': '#1f77b4', 'DE': '#ff7f0e', 'Hybrid': '#2ca02c'}


def plot_convergence_curves(all_histories, save_path=None, metric='best_fitness'):
    fig, ax = plt.subplots(figsize=(10, 6))

    for alg, histories in all_histories.items():
        if not histories:
            continue
        curves = np.array([h[metric] for h in histories])
        mean_curve = curves.mean(axis=0)
        std_curve = curves.std(axis=0)
        gens = np.arange(1, len(mean_curve) + 1)

        ax.plot(gens, mean_curve, label=alg, color=COLORS.get(alg, 'gray'), linewidth=2)
        ax.fill_between(gens, mean_curve - std_curve, mean_curve + std_curve,
                        color=COLORS.get(alg, 'gray'), alpha=0.2)

    ax.set_xlabel('Generation', fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f'Convergence: {metric.replace("_", " ").title()}', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_box_comparison(df, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metrics = ['coverage', 'weight', 'fitness']
    titles = ['Coverage (cells)', 'Passenger Weight', 'Fitness']

    algorithms = sorted(df['algorithm'].unique())
    box_colors = [COLORS.get(a, 'gray') for a in algorithms]

    for ax, metric, title in zip(axes, metrics, titles):
        data = [df[df['algorithm'] == alg][metric].values for alg in algorithms]
        bp = ax.boxplot(data, labels=algorithms, patch_artist=True)
        for patch, color in zip(bp['boxes'], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(metric.title())
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('GA vs DE vs Hybrid', fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_sensor_placement(env, individual, title="Sensor Placement",
                           sensor_range_m=200, save_path=None):
    fig, ax = plt.subplots(figsize=(11, 9))

    display_layer = env.data_layer.copy()
    display_layer[env.occupancy_layer == 1] = -1

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_under('#444444')

    positive = display_layer[display_layer > 0]
    vmin = float(positive.min()) if positive.size > 0 else 0.01
    vmax = max(1.0, float(display_layer.max()))
    norm = mcolors.LogNorm(vmin=max(0.01, vmin), vmax=vmax)
    im = ax.imshow(display_layer, origin='lower', cmap=cmap, norm=norm)

    r_limit = sensor_range_m / env.resolution
    for s_r, s_c in individual:
        circle = plt.Circle((s_c, s_r), r_limit, color='cyan', alpha=0.15,
                            ec='cyan', linewidth=1)
        ax.add_patch(circle)

    ax.scatter(individual[:, 1], individual[:, 0], color='cyan', edgecolors='black',
               s=120, marker='*', label='Sensors', zorder=5)

    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.legend(loc='upper right')
    plt.colorbar(im, ax=ax, label='Passenger Density')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_coverage_heatmap(env, individual, sensor_range_m=200, save_path=None):
    rows, cols = env.grid_shape
    coverage_count = np.zeros((rows, cols), dtype=int)
    r_limit = int(sensor_range_m / env.resolution)

    for s_r, s_c in individual:
        s_r, s_c = int(s_r), int(s_c)
        for dr in range(-r_limit, r_limit + 1):
            for dc in range(-r_limit, r_limit + 1):
                tr, tc = s_r + dr, s_c + dc
                if 0 <= tr < rows and 0 <= tc < cols:
                    if (dr ** 2 + dc ** 2) <= r_limit ** 2:
                        if env.check_los((s_r, s_c), (tr, tc)):
                            coverage_count[tr, tc] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(coverage_count, origin='lower', cmap='viridis')
    ax.scatter(individual[:, 1], individual[:, 0], color='red', edgecolors='white',
               s=100, marker='*', zorder=5)
    ax.set_title('Coverage / Redundancy Heatmap', fontsize=12)
    plt.colorbar(im, ax=ax, label='# sensors covering cell')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_scenario_comparison(scenario_df, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 6))

    pivot = scenario_df.groupby(['scenario', 'algorithm'])['fitness'].mean().unstack()
    pivot.plot(kind='bar', ax=ax, color=[COLORS.get(c, 'gray') for c in pivot.columns],
               edgecolor='black', alpha=0.8)

    ax.set_title('Algorithms across scenarios', fontsize=13)
    ax.set_ylabel('Mean Fitness')
    ax.set_xlabel('Scenario')
    ax.legend(title='Algorithm')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


def plot_environment(env, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    im1 = axes[0].imshow(env.data_layer, origin='lower', cmap='YlOrRd')
    axes[0].set_title('Passenger Density')
    plt.colorbar(im1, ax=axes[0])

    im2 = axes[1].imshow(env.occupancy_layer, origin='lower', cmap='gray_r')
    axes[1].set_title('Buildings (1 = blocked)')
    plt.colorbar(im2, ax=axes[1])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig
