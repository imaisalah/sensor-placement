import numpy as np
from src.fitness import evaluate_fitness, repair_individual


class HybridGADE:
    # bnedmog DE mutation ma3 GA crossover w selection
    def __init__(self, env, pop_size=40, num_sensors=10, gens=50,
                 F=0.5, CR=0.7, mutation_rate=0.1, elitism=2,
                 tournament_size=3):
        self.env = env
        self.pop_size = pop_size
        self.num_sensors = num_sensors
        self.gens = gens
        self.F = F
        self.CR = CR
        self.mutation_rate = mutation_rate
        self.elitism = elitism
        self.tournament_size = tournament_size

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

    def _de_mutation(self, target_idx):
        # mutation men DE: A + F*(B-C)
        indices = [i for i in range(self.pop_size) if i != target_idx]
        a_idx, b_idx, c_idx = np.random.choice(indices, 3, replace=False)

        a = self.population[a_idx].astype(float)
        b = self.population[b_idx].astype(float)
        c = self.population[c_idx].astype(float)

        mutant = a + self.F * (b - c)
        rows, cols = self.env.grid_shape
        mutant[:, 0] = np.clip(mutant[:, 0], 0, rows - 1)
        mutant[:, 1] = np.clip(mutant[:, 1], 0, cols - 1)
        return mutant.astype(int)

    def _ga_binomial_crossover(self, parent, mutant):
        child = np.copy(parent)
        j_rand = np.random.randint(0, self.num_sensors)
        for s in range(self.num_sensors):
            if np.random.rand() < self.CR or s == j_rand:
                child[s] = mutant[s]
        return child

    def _ga_random_mutation(self, individual):
        # GA random mutation 3ashan ne7afez 3la el diversity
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

    def _tournament_selection(self, fitness_values):
        contenders = np.random.choice(self.pop_size, self.tournament_size, replace=False)
        return int(contenders[np.argmax([fitness_values[i] for i in contenders])])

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

            new_pop = [self.population[sorted_idx[i]] for i in range(self.elitism)]

            for i in range(self.pop_size - self.elitism):
                target_idx = self._tournament_selection(fitness_values)

                mutant = self._de_mutation(target_idx)
                child = self._ga_binomial_crossover(self.population[target_idx], mutant)
                child = self._ga_random_mutation(child)
                child = repair_individual(child, self.env)

                child_fitness = evaluate_fitness(child, self.env)['fitness']
                if child_fitness > fitness_values[target_idx]:
                    new_pop.append(child)
                else:
                    new_pop.append(self.population[target_idx])

            self.population = new_pop[:self.pop_size]

            if verbose and (gen + 1) % 10 == 0:
                print(f"  Hybrid gen {gen+1}/{self.gens} | best={fitness_values[best_idx]:.2f}")

        final_fitness = [evaluate_fitness(ind, self.env) for ind in self.population]
        best_final_idx = np.argmax([f['fitness'] for f in final_fitness])
        return self.population[best_final_idx], final_fitness[best_final_idx]
