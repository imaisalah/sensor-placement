import numpy as np
from src.fitness import evaluate_fitness, repair_individual


class GeneticAlgorithm:
    def __init__(self, env, pop_size=40, num_sensors=10, gens=50,
                 crossover_rate=0.8, mutation_rate=0.1, elitism=2,
                 tournament_size=3, crossover_type='single_point',
                 selection_type='tournament'):
        self.env = env
        self.pop_size = pop_size
        self.num_sensors = num_sensors
        self.gens = gens
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.tournament_size = tournament_size
        self.crossover_type = crossover_type
        self.selection_type = selection_type

        self.population = self._initialize_population()
        self.history = {'best_fitness': [], 'mean_fitness': [],
                        'best_coverage': [], 'best_weight': []}

    def _initialize_population(self):
        # bn3'ayar el sensors random men 8eer ma yedkholo el mabany
        rows, cols = self.env.grid_shape
        pop = []
        while len(pop) < self.pop_size:
            individual = []
            attempts = 0
            while len(individual) < self.num_sensors and attempts < 1000:
                r = np.random.randint(0, rows)
                c = np.random.randint(0, cols)
                if self.env.occupancy_layer[r, c] == 0:
                    individual.append([r, c])
                attempts += 1
            if len(individual) == self.num_sensors:
                pop.append(np.array(individual))
        return pop

    def _tournament_selection(self, fitness_values):
        contenders = np.random.choice(self.pop_size, self.tournament_size, replace=False)
        best_idx = contenders[np.argmax([fitness_values[i] for i in contenders])]
        return self.population[best_idx]

    def _roulette_selection(self, fitness_values):
        f = np.array(fitness_values)
        f = f - f.min() + 1e-6
        probs = f / f.sum()
        idx = np.random.choice(self.pop_size, p=probs)
        return self.population[idx]

    def _select_parent(self, fitness_values):
        if self.selection_type == 'tournament':
            return self._tournament_selection(fitness_values)
        return self._roulette_selection(fitness_values)

    def _crossover(self, parent1, parent2):
        # crossover bynfez bel rate, lw l2 berga3 nafs el parent
        if np.random.rand() > self.crossover_rate:
            return np.copy(parent1)

        if self.crossover_type == 'single_point':
            point = np.random.randint(1, self.num_sensors)
            child = np.vstack([parent1[:point], parent2[point:]])
        elif self.crossover_type == 'two_point':
            p1 = np.random.randint(1, self.num_sensors - 1)
            p2 = np.random.randint(p1 + 1, self.num_sensors)
            child = np.vstack([parent1[:p1], parent2[p1:p2], parent1[p2:]])
        else:
            mask = np.random.rand(self.num_sensors) < 0.5
            child = np.where(mask[:, None], parent1, parent2)
        return child.copy()

    def _mutate(self, individual):
        rows, cols = self.env.grid_shape
        mutated = np.copy(individual)
        for s_idx in range(self.num_sensors):
            if np.random.rand() < self.mutation_rate:
                attempts = 0
                while attempts < 100:
                    nr = np.random.randint(0, rows)
                    nc = np.random.randint(0, cols)
                    if self.env.occupancy_layer[nr, nc] == 0:
                        mutated[s_idx] = [nr, nc]
                        break
                    attempts += 1
        return mutated

    def evolve(self, verbose=False):
        for gen in range(self.gens):
            fitness_data = [evaluate_fitness(ind, self.env) for ind in self.population]
            fitness_values = [fd['fitness'] for fd in fitness_data]

            sorted_idx = np.argsort(fitness_values)[::-1]
            best_idx = sorted_idx[0]

            self.history['best_fitness'].append(fitness_values[best_idx])
            self.history['mean_fitness'].append(np.mean(fitness_values))
            self.history['best_coverage'].append(fitness_data[best_idx]['coverage'])
            self.history['best_weight'].append(fitness_data[best_idx]['weight'])

            # elitism: bnakhod a7san 2 fel pop el gdeed
            new_pop = [self.population[sorted_idx[i]] for i in range(self.elitism)]

            while len(new_pop) < self.pop_size:
                parent1 = self._select_parent(fitness_values)
                parent2 = self._select_parent(fitness_values)
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                child = repair_individual(child, self.env)
                new_pop.append(child)

            self.population = new_pop[:self.pop_size]

            if verbose and (gen + 1) % 10 == 0:
                print(f"  GA gen {gen+1}/{self.gens} | best={fitness_values[best_idx]:.2f}")

        final_fitness = [evaluate_fitness(ind, self.env) for ind in self.population]
        best_final_idx = np.argmax([f['fitness'] for f in final_fitness])
        return self.population[best_final_idx], final_fitness[best_final_idx]
