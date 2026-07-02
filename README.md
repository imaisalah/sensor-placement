# Smart City IoT Sensor Placement

Optimisation of IoT sensor placement in a smart city grid using GA, DE, and a Hybrid GA-DE.

## Setup

```bash
pip install -r requirements.txt
```

## Run

Full experimental pipeline (3-way comparison + scenarios + plots):

```bash
python main.py --runs 10 --gens 30 --sensors 10
```

Arguments:
- `--runs` number of independent runs per algorithm (default 10)
- `--gens` generations per run (default 30)
- `--sensors` number of sensors (default 10)
- `--no-scenarios` skip multi-scenario analysis

Outputs go to `results/` (CSVs + PNGs).

## Streamlit UI

```bash
streamlit run ui/app.py
```

## Structure

```
src/
  environment.py        grid + buildings + passenger hotspots
  fitness.py            coverage, weight, redundancy, LOS, repair
  experiments.py        multi-run + multi-scenario
  visualization.py      convergence, box, heatmap, placement
  algorithms/
    genetic.py          GA (tournament + crossover + mutation + elitism)
    differential.py     DE (rand/1/bin, best/1/bin, greedy)
    hybrid.py           Hybrid GA-DE
ui/
  app.py                Streamlit interface
main.py                 pipeline runner
report/REPORT.pdf       full report
```

## Notes

- Default sensor range: 200m, grid resolution: 20m.
- Constraint handling: restricted initialisation + repair after mutation.
- Line-of-sight check uses Bresenham-like traversal over the occupancy layer.
