import numpy as np


class SmartCityEnvironment:
    def __init__(self, grid_shape=(100, 100), resolution=20, seed=42):
        self.grid_shape = grid_shape
        self.resolution = resolution
        self.rng = np.random.RandomState(seed)
        self.data_layer = np.zeros(grid_shape)
        self.occupancy_layer = np.zeros(grid_shape)

    def generate_synthetic_scenario(self, building_density=0.15, num_hotspots=8,
                                     hotspot_intensity=1000):
        self._generate_buildings(building_density)
        self._generate_passenger_hotspots(num_hotspots, hotspot_intensity)
        return self

    def _generate_buildings(self, density):
        rows, cols = self.grid_shape
        self.occupancy_layer = np.zeros(self.grid_shape)
        target_blocked = int(rows * cols * density)
        num_blocks = max(5, target_blocked // 25)

        for _ in range(num_blocks):
            br = self.rng.randint(0, rows)
            bc = self.rng.randint(0, cols)
            bw = self.rng.randint(3, 8)
            bh = self.rng.randint(3, 8)
            r1, r2 = max(0, br - bh // 2), min(rows, br + bh // 2)
            c1, c2 = max(0, bc - bw // 2), min(cols, bc + bw // 2)
            self.occupancy_layer[r1:r2, c1:c2] = 1

    def _generate_passenger_hotspots(self, num_hotspots, intensity):
        rows, cols = self.grid_shape
        self.data_layer = np.zeros(self.grid_shape)

        for _ in range(num_hotspots):
            cr = self.rng.randint(rows // 10, rows - rows // 10)
            cc = self.rng.randint(cols // 10, cols - cols // 10)
            sigma = self.rng.uniform(3, 8)
            peak = self.rng.uniform(intensity * 0.3, intensity)

            for r in range(max(0, cr - 20), min(rows, cr + 20)):
                for c in range(max(0, cc - 20), min(cols, cc + 20)):
                    dist_sq = (r - cr) ** 2 + (c - cc) ** 2
                    self.data_layer[r, c] += peak * np.exp(-dist_sq / (2 * sigma ** 2))

        self.data_layer[self.occupancy_layer == 1] = 0

    def check_los(self, sensor_pos, target_pos):
        r0, c0 = sensor_pos
        r1, c1 = target_pos
        num_steps = max(abs(r1 - r0), abs(c1 - c0))
        if num_steps == 0:
            return True

        for i in range(1, num_steps + 1):
            r = int(r0 + i * (r1 - r0) / num_steps)
            c = int(c0 + i * (c1 - c0) / num_steps)
            if 0 <= r < self.grid_shape[0] and 0 <= c < self.grid_shape[1]:
                if self.occupancy_layer[r, c] == 1:
                    return False
        return True

    def get_feasible_cells(self):
        free_mask = self.occupancy_layer == 0
        rows, cols = np.where(free_mask)
        return list(zip(rows, cols))
