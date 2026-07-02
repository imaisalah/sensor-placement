import numpy as np
from src.fitness import evaluate_fitness, repair_individual


class DifferentialEvolution:
    def __init__(self, env, pop_size=40, num_sensors=10, gens=50,
                 F=0.5, CR=0.7, strategy='rand/1/bin'):
        self.env = env
        self.pop_size = pop_size
        self.num_sensors = num_sensors
        self.gens = gens
        self.F = F
        self.CR = CR
        self.strategy = strategy

        self.population = self._initialize_population()
        self.history = {'best_fitness': [], 'mean_fitness': [],
                        'best_coverage': [], 'best_weight': []}

    def _initialize_population(self):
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

    def _mutate_de(self, target_idx, best_idx=None):
        # mo3adlet el mutation: A + F*(B-C)
        indices = [i for i in range(self.pop_size) if i != target_idx]

        if self.strategy == 'best/1/bin' and best_idx is not None:
            indices = [i for i in indices if i != best_idx]
            b_idx, c_idx = np.random.choice(indices, 2, replace=False)
            mutant = (self.population[best_idx].astype(float) +
                      self.F * (self.population[b_idx].astype(float) -
                                self.population[c_idx].astype(float)))
        else:
            a_idx, b_idx, c_idx = np.random.choice(indices, 3, replace=False)
            mutant = (self.population[a_idx].astype(float) +
                      self.F * (self.population[b_idx].astype(float) -
                                self.population[c_idx].astype(float)))

        rows, cols = self.env.grid_shape
        mutant[:, 0] = np.clip(mutant[:, 0], 0, rows - 1)
        mutant[:, 1] = np.clip(mutant[:, 1], 0, cols - 1)
        return mutant.astype(int)

    def _binomial_crossover(self, parent, mutant):
        # binomial: kol gene bya5od men el mutant be e7tmal CR
        child = np.copy(parent)
        j_rand = np.random.randint(0, self.num_sensors)
        for s in range(self.num_sensors):
            if np.random.rand() < self.CR or s == j_rand:
                child[s] = mutant[s]
        return child

    def evolve(self, verbose=False):
        for gen in range(self.gens):
            fitness_data = [evaluate_fitness(ind, self.env) for ind in self.population]
            fitness_values = [fd['fitness'] for fd in fitness_data]
            best_idx = int(np.argmax(fitness_values))

            self.history['best_fitness'].append(fitness_values[best_idx])
            self.history['mean_fitness'].append(np.mean(fitness_values))
            self.history['best_coverage'].append(fitness_data[best_idx]['coverage'])
            self.history['best_weight'].append(fitness_data[best_idx]['weight'])

            new_pop = []
            for i in range(self.pop_size):
                mutant = self._mutate_de(i, best_idx)
                child = self._binomial_crossover(self.population[i], mutant)
                child = repair_individual(child, self.env)

                # greedy selection: el child bya5od makan el parent bs lw a7san
                child_fitness = evaluate_fitness(child, self.env)['fitness']
                if child_fitness > fitness_values[i]:
                    new_pop.append(child)
                else:
                    new_pop.append(self.population[i])

            self.population = new_pop

            if verbose and (gen + 1) % 10 == 0:
                print(f"  DE gen {gen+1}/{self.gens} | best={fitness_values[best_idx]:.2f}")

        final_fitness = [evaluate_fitness(ind, self.env) for ind in self.population]
        best_final_idx = np.argmax([f['fitness'] for f in final_fitness])
        return self.population[best_final_idx], final_fitness[best_final_idx]
