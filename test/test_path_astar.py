import unittest
import sys
import os
import heapq

sys.path.insert(0, os.path.join(os.path.dirname(sys.path[0]), "src"))
from molearn.analysis.path import (_astar, _neighbors, _rank_normalise,
                                   _cell_weights, _grid_distance, _step_length, get_path,
                                   get_path_aggregate, get_point_index)

import numpy as np


def reference_ranks(landscape):
    '''
    Rank of each value of a landscape scaled between 0 and 1, with equal
    values sharing the mean of their ranks. Written independently of molearn.
    '''
    flat = landscape.ravel()
    sorted_values = np.sort(flat)
    ranks = np.empty(len(flat))
    for i, value in enumerate(flat):
        positions = np.where(sorted_values == value)[0]
        ranks[i] = np.mean(positions)

    return (ranks / (len(flat) - 1)).reshape(landscape.shape)


def reference_cost(start, goal, landscape, steepness, prefer="low", dx=1.0, dy=1.0, edge_lengths=None):
    '''
    Lowest cost of a path between two cells, obtained with an independent
    Dijkstra search. A step between two neighbouring cells costs its length,
    times the mean of exp(steepness * rank) of the two cells. If edge lengths
    are given (dictionary, pair of cells -> length), they replace the length
    of the steps.
    '''
    ranks = reference_ranks(landscape)
    if prefer == "high":
        ranks = 1.0 - ranks

    weights = np.exp(steepness * ranks)
    best = np.full(weights.shape, np.inf)
    best[start] = 0.0
    heap = [(0.0, start)]
    while len(heap) > 0:
        cost, cell = heapq.heappop(heap)
        if cell == goal:
            return cost

        if cost > best[cell]:
            continue

        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                x = cell[0] + sx
                y = cell[1] + sy
                if sx == 0 and sy == 0:
                    continue

                if x < 0 or y < 0 or x >= weights.shape[0] or y >= weights.shape[1]:
                    continue

                if edge_lengths is None:
                    length = np.sqrt((sx * dx)**2 + (sy * dy)**2)
                else:
                    length = edge_lengths[frozenset((cell, (x, y)))]

                new_cost = cost + length * 0.5 * (weights[cell] + weights[x, y])
                if new_cost < best[x, y]:
                    best[x, y] = new_cost
                    heapq.heappush(heap, (new_cost, (x, y)))

    return np.inf


def random_landscape(size, seed):
    '''
    Smooth landscape built as a sum of Gaussian bumps, with values in [0, 1].
    '''
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    landscape = np.zeros((size, size))
    for _ in range(10):
        cx, cy = rng.uniform(0, size, 2)
        width = rng.uniform(2, 5)
        height = rng.uniform(0.3, 1.0)
        landscape += height * np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * width**2))

    return (landscape - landscape.min()) / (landscape.max() - landscape.min())


class Test_CellWeights(unittest.TestCase):

    def test_rank_normalise(self):
        landscape = np.array([[5.0, 1.0], [3.0, 9.0]])
        expected = np.array([[2.0, 0.0], [1.0, 3.0]]) / 3
        self.assertTrue(np.allclose(_rank_normalise(landscape), expected))

    def test_rank_normalise_ties_and_missing_values(self):
        landscape = np.array([[1.0, 1.0, 2.0], [np.nan, 4.0, 4.0]])
        normalised = _rank_normalise(landscape)
        self.assertTrue(np.allclose(normalised[0], [0.125, 0.125, 0.5]))
        self.assertTrue(np.isnan(normalised[1, 0]))
        self.assertTrue(np.allclose(normalised[1, 1:], [0.875, 0.875]))

    def test_rank_normalise_matches_reference(self):
        landscape = random_landscape(12, seed=5)
        self.assertTrue(np.allclose(_rank_normalise(landscape), reference_ranks(landscape)))

    def test_weights(self):
        landscape = np.array([[5.0, 1.0], [3.0, np.nan]])
        low = _cell_weights(landscape, steepness=2.0, prefer="low")
        high = _cell_weights(landscape, steepness=2.0, prefer="high")
        self.assertTrue(np.allclose(low, np.exp([[2.0, 0.0], [1.0, 2.0]])))
        self.assertTrue(np.allclose(high, np.exp([[0.0, 2.0], [1.0, 2.0]])))
        self.assertTrue(np.all(_cell_weights(landscape, steepness=0) == 1.0))

    def test_invalid_parameters(self):
        landscape = np.zeros((3, 3))
        with self.assertRaises(ValueError):
            _cell_weights(landscape, prefer="medium")

        for steepness in (-1, "steep", None, np.nan):
            with self.assertRaises(ValueError):
                _cell_weights(landscape, steepness=steepness)

    def test_grid_distance(self):
        self.assertEqual(_grid_distance((0, 0), (0, 0)), 0)
        self.assertAlmostEqual(_grid_distance((0, 0), (3, 3)), 3 * np.sqrt(2))
        self.assertAlmostEqual(_grid_distance((1, 5), (4, 0), dx=2.0, dy=0.5), 3 * np.sqrt(4.25) + 2 * 0.5)


class Test_PathSearch(unittest.TestCase):

    def setUp(self):
        self.size = 20
        self.landscape = random_landscape(self.size, seed=1)
        rng = np.random.default_rng(2)
        self.pairs = []
        for _ in range(15):
            start = (int(rng.integers(0, self.size)), int(rng.integers(0, self.size)))
            goal = (int(rng.integers(0, self.size)), int(rng.integers(0, self.size)))
            self.pairs.append((start, goal))

    def found_cost(self, start, goal, landscape, **kwargs):
        came_from, cost_so_far = _astar(np.array(start), np.array(goal), landscape, **kwargs)
        return cost_so_far[int(np.ravel_multi_index(goal, landscape.shape))]

    def path_cells(self, start, goal, landscape, **kwargs):
        came_from, cost_so_far = _astar(np.array(start), np.array(goal), landscape, **kwargs)
        cell = int(np.ravel_multi_index(goal, landscape.shape))
        cells = [cell]
        while came_from[cell] != cell:
            cell = came_from[cell]
            cells.append(cell)

        return cells[::-1]

    def test_path_cost_is_optimal(self):
        for steepness in (0.0, 2.0, 6.0):
            for prefer in ("low", "high"):
                for start, goal in self.pairs:
                    found = self.found_cost(start, goal, self.landscape, steepness=steepness, prefer=prefer)
                    expected = reference_cost(start, goal, self.landscape, steepness, prefer)
                    self.assertTrue(np.isclose(found, expected, rtol=1e-9, atol=1e-12),
                                    msg=f"steepness {steepness}, prefer {prefer}, {start} to {goal}: cost {found}, expected {expected}")

    def test_path_cost_is_optimal_on_anisotropic_grid(self):
        for start, goal in self.pairs:
            found = self.found_cost(start, goal, self.landscape, steepness=3.0, dx=0.3, dy=1.7)
            expected = reference_cost(start, goal, self.landscape, 3.0, dx=0.3, dy=1.7)
            self.assertTrue(np.isclose(found, expected, rtol=1e-9, atol=1e-12))

    def test_path_independent_of_units_and_extreme_values(self):
        # the same landscape with different offset, range, or distribution of values must yield the same path
        zscore = (self.landscape - self.landscape.mean()) / self.landscape.std()
        variants = [self.landscape * 1000 - 50000,
                    self.landscape * 1e-4,
                    np.exp(3 * zscore)]
        for start, goal in self.pairs:
            expected = self.path_cells(start, goal, self.landscape, steepness=3.0)
            for variant in variants:
                self.assertEqual(self.path_cells(start, goal, variant, steepness=3.0), expected)

    def test_prefer_high_is_prefer_low_on_inverted_landscape(self):
        for start, goal in self.pairs:
            high = self.found_cost(start, goal, self.landscape, steepness=3.0, prefer="high")
            low_inverted = self.found_cost(start, goal, -self.landscape, steepness=3.0, prefer="low")
            self.assertTrue(np.isclose(high, low_inverted))

    def test_null_steepness_yields_shortest_path(self):
        for start, goal in self.pairs:
            found = self.found_cost(start, goal, self.landscape, steepness=0)
            self.assertAlmostEqual(found, _grid_distance(start, goal))

    def test_steepness_trades_length_for_value(self):
        # the larger the steepness, the longer the path, and the more favourable the cells it crosses
        ranks = _rank_normalise(self.landscape)
        start, goal = (1, 1), (18, 17)
        lengths = []
        mean_ranks = []
        for steepness in (0.0, 2.0, 8.0):
            cells = self.path_cells(start, goal, self.landscape, steepness=steepness)
            cells_2d = [np.unravel_index(c, self.landscape.shape) for c in cells]
            lengths.append(sum(_grid_distance(a, b) for a, b in zip(cells_2d[:-1], cells_2d[1:])))
            mean_ranks.append(np.mean([ranks[c] for c in cells_2d]))

        self.assertTrue(lengths[0] <= lengths[1] <= lengths[2])
        self.assertTrue(mean_ranks[0] >= mean_ranks[1] >= mean_ranks[2])
        self.assertTrue(mean_ranks[2] < mean_ranks[0])

    def test_path_avoids_wall(self):
        # a wall with a single gap: with a large enough steepness, the path must go through the gap
        landscape = np.zeros((9, 9))
        landscape[4, :] = 1000.0
        landscape[4, 8] = 0.0
        axis = np.arange(9, dtype=float)
        traj, score = get_path(np.array([0, 0]), np.array([8, 0]), landscape, axis, axis, smooth=1, steepness=20)
        self.assertTrue(np.any(np.all(traj == np.array([4.0, 8.0]), axis=1)))
        self.assertEqual(np.sum(score), 0.0)

        # the opposite preference follows the wall
        traj, score = get_path(np.array([4, 0]), np.array([4, 7]), landscape, axis, axis, smooth=1, steepness=20, prefer="high")
        self.assertTrue(np.all(traj[:, 0] == 4.0))

    def test_path_avoids_cells_without_value(self):
        landscape = np.zeros((7, 7))
        landscape[3, 1:6] = np.nan
        axis = np.arange(7, dtype=float)
        traj, score = get_path(np.array([0, 3]), np.array([6, 3]), landscape, axis, axis, smooth=1, steepness=10)
        self.assertFalse(np.any(np.isnan(score)))

    def test_neighbors(self):
        self.assertEqual(len(_neighbors(0, (5, 5))), 3)
        self.assertEqual(len(_neighbors(np.int64(12), (5, 5))), 8)
        self.assertEqual(len(_neighbors([0, 2], (5, 5), flattened=False)), 5)
        with self.assertRaises(ValueError):
            _neighbors([1, 2, 3], (5, 5))


def random_edge_lengths(size, seed):
    '''
    Length of every step between neighbouring cells of a square grid, between
    0.2 and 5 times the distance covered. Returned both as a dictionary (pair
    of cells -> length), and in the array format expected by get_path.
    '''
    rng = np.random.default_rng(seed)
    edges = {}
    array = np.full((size, size, 4), np.nan)
    for x in range(size):
        for y in range(size):
            for k, (sx, sy) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
                if x + sx >= size or y + sy < 0 or y + sy >= size:
                    continue

                length = rng.uniform(0.2, 5.0) * np.hypot(sx, sy)
                edges[frozenset(((x, y), (x + sx, y + sy)))] = length
                array[x, y, k] = length

    return edges, array


def grid_distances(size, dx=1.0, dy=1.0):
    '''
    Distance covered by every step between neighbouring cells, in the array format expected by get_path.
    '''
    array = np.zeros((size, size, 4))
    array[:, :] = [dx, dy, np.hypot(dx, dy), np.hypot(dx, dy)]
    return array


class Test_PathSearchWithStepLengths(unittest.TestCase):

    def setUp(self):
        self.size = 20
        self.landscape = random_landscape(self.size, seed=1)
        self.edges, self.step_lengths = random_edge_lengths(self.size, seed=10)
        self.start = (2, 3)
        self.goal = (17, 15)

    def path_cells(self, came_from, goal):
        cells = [int(np.ravel_multi_index(goal, self.landscape.shape))]
        while came_from[cells[-1]] != cells[-1]:
            cells.append(came_from[cells[-1]])

        cells.reverse()
        return [tuple(int(v) for v in np.unravel_index(c, self.landscape.shape)) for c in cells]

    def test_step_length(self):
        step_lengths = np.full((3, 3, 4), np.nan)
        step_lengths[1, 1] = [2.0, 3.0, 4.0, 5.0]
        step_lengths[0, 1, 0] = 6.0
        step_lengths[1, 0, 1] = 7.0
        step_lengths[0, 0, 2] = 8.0
        step_lengths[0, 2, 3] = 9.0
        # the eight steps leaving the central cell
        self.assertEqual(_step_length((1, 1), (2, 1), step_lengths=step_lengths), 2.0)
        self.assertEqual(_step_length((1, 1), (1, 2), step_lengths=step_lengths), 3.0)
        self.assertEqual(_step_length((1, 1), (2, 2), step_lengths=step_lengths), 4.0)
        self.assertEqual(_step_length((1, 1), (2, 0), step_lengths=step_lengths), 5.0)
        self.assertEqual(_step_length((1, 1), (0, 1), step_lengths=step_lengths), 6.0)
        self.assertEqual(_step_length((1, 1), (1, 0), step_lengths=step_lengths), 7.0)
        self.assertEqual(_step_length((1, 1), (0, 0), step_lengths=step_lengths), 8.0)
        self.assertEqual(_step_length((1, 1), (0, 2), step_lengths=step_lengths), 9.0)
        # a step has the same length in both directions
        self.assertEqual(_step_length((2, 0), (1, 1), step_lengths=step_lengths), 5.0)
        # without step lengths, the length is the distance on the grid
        self.assertAlmostEqual(_step_length((0, 0), (1, 1), dx=3.0, dy=4.0), 5.0)

    def test_grid_distances_change_nothing(self):
        for dx, dy in ((1.0, 1.0), (0.3, 1.7)):
            for steepness in (0.0, 2.0, 6.0):
                came_from, cost = _astar(self.start, self.goal, self.landscape, steepness=steepness, dx=dx, dy=dy)
                came_from_s, cost_s = _astar(self.start, self.goal, self.landscape, steepness=steepness, dx=dx, dy=dy,
                                             step_lengths=grid_distances(self.size, dx, dy))
                goal = int(np.ravel_multi_index(self.goal, self.landscape.shape))
                self.assertAlmostEqual(cost[goal], cost_s[goal])

    def test_path_cost_is_optimal(self):
        goal = int(np.ravel_multi_index(self.goal, self.landscape.shape))
        for steepness in (0.0, 1.0, 4.0, 8.0):
            for dx, dy in ((1.0, 1.0), (0.3, 1.7)):
                came_from, cost = _astar(self.start, self.goal, self.landscape, steepness=steepness,
                                         dx=dx, dy=dy, step_lengths=self.step_lengths)
                expected = reference_cost(self.start, self.goal, self.landscape, steepness,
                                          dx=dx, dy=dy, edge_lengths=self.edges)
                self.assertAlmostEqual(cost[goal], expected, places=8)

    def test_null_steepness_follows_short_steps(self):
        # steps are as long as the distance covered, apart from those around a band of cells, 10 times longer, with a gap at the top
        step_lengths = grid_distances(self.size)
        for y in range(15):
            for x in (9, 10):
                step_lengths[x, y] *= 10.0

        start, goal = (3, 5), (17, 5)
        flat = np.zeros((self.size, self.size))
        came_from, cost = _astar(start, goal, flat, steepness=0.0, step_lengths=step_lengths)
        cells = self.path_cells(came_from, goal)
        crossing = [c for c in cells if c[0] == 10]
        self.assertTrue(all(c[1] >= 15 for c in crossing))
        # without step lengths, the path is the straight line through the band
        came_from, cost = _astar(start, goal, flat, steepness=0.0)
        self.assertIn((10, 5), self.path_cells(came_from, goal))

    def test_get_path_and_aggregate_forward_step_lengths(self):
        axis = np.linspace(0.0, 1.9, self.size)
        expected, _ = _astar(self.start, self.goal, self.landscape, steepness=0.0,
                             dx=0.1, dy=0.1, step_lengths=self.step_lengths)
        cells = self.path_cells(expected, self.goal)
        traj, score = get_path(self.start, self.goal, self.landscape, axis, axis, smooth=1,
                               steepness=0.0, step_lengths=self.step_lengths)
        self.assertTrue(np.allclose(traj, [[axis[c[0]], axis[c[1]]] for c in cells]))
        plain, _ = get_path(self.start, self.goal, self.landscape, axis, axis, smooth=1, steepness=0.0)
        self.assertFalse(len(plain) == len(traj) and np.allclose(plain, traj))
        chain = get_path_aggregate(np.array([self.start, self.goal]), self.landscape, axis, axis,
                                   input_is_index=True, steepness=0.0, step_lengths=self.step_lengths)
        smoothed, _ = get_path(self.start, self.goal, self.landscape, axis, axis,
                               steepness=0.0, step_lengths=self.step_lengths)
        self.assertTrue(np.allclose(chain, smoothed))

    def test_steps_leading_outside_the_grid_are_ignored(self):
        # values stored for steps leaving the grid have no effect, whatever they are
        altered = self.step_lengths.copy()
        altered[-1, :, 0] = -1.0
        altered[-1, :, 2] = -1.0
        altered[-1, :, 3] = np.nan
        altered[:, -1, 1] = np.inf
        altered[:, -1, 2] = np.inf
        altered[:, 0, 3] = 1e9
        came_from, cost = _astar(self.start, self.goal, self.landscape, step_lengths=self.step_lengths)
        came_from_a, cost_a = _astar(self.start, self.goal, self.landscape, step_lengths=altered)
        goal = int(np.ravel_multi_index(self.goal, self.landscape.shape))
        self.assertEqual(cost[goal], cost_a[goal])

    def test_invalid_step_lengths(self):
        with self.assertRaises(ValueError):
            _astar(self.start, self.goal, self.landscape, step_lengths=np.ones((self.size, self.size)))

        with self.assertRaises(ValueError):
            _astar(self.start, self.goal, self.landscape, step_lengths=self.step_lengths[:-1])

        for wrong in (np.nan, -1.0):
            step_lengths = self.step_lengths.copy()
            step_lengths[4, 4, 0] = wrong
            with self.assertRaises(ValueError):
                _astar(self.start, self.goal, self.landscape, step_lengths=step_lengths)


class Test_GetPath(unittest.TestCase):

    def setUp(self):
        self.size = 20
        self.landscape = random_landscape(self.size, seed=3) * 1000
        self.xvals = np.linspace(-2.0, 2.0, self.size)
        self.yvals = np.linspace(10.0, 30.0, self.size)

    def test_path_includes_start_and_end(self):
        start = np.array([2, 3])
        goal = np.array([15, 11])
        for smooth in (1, 3, 5):
            traj, score = get_path(start, goal, self.landscape, self.xvals, self.yvals, smooth=smooth)
            self.assertTrue(np.allclose(traj[0], [self.xvals[2], self.yvals[3]]))
            self.assertTrue(np.allclose(traj[-1], [self.xvals[15], self.yvals[11]]))
            self.assertEqual(len(traj), len(score))

    def test_score_reports_landscape_values(self):
        start = np.array([2, 3])
        goal = np.array([15, 11])
        traj, score = get_path(start, goal, self.landscape, self.xvals, self.yvals, smooth=1)
        for point, value in zip(traj, score):
            idx = get_point_index(point, self.xvals, self.yvals)
            self.assertEqual(value, self.landscape[idx[0], idx[1]])

    def test_consecutive_points_are_adjacent_cells(self):
        traj, score = get_path(np.array([0, 0]), np.array([19, 7]), self.landscape,
                               np.arange(self.size, dtype=float), np.arange(self.size, dtype=float), smooth=1)
        steps = np.abs(np.diff(traj, axis=0))
        self.assertTrue(np.all(steps.max(axis=1) == 1))

    def test_grid_spacing_is_taken_from_axes(self):
        # on a featureless landscape the path is the shortest one, in the units of the axes
        landscape = np.zeros((10, 10))
        xvals = np.arange(10) * 5.0
        yvals = np.arange(10) * 0.1
        traj, score = get_path(np.array([0, 0]), np.array([9, 4]), landscape, xvals, yvals, smooth=1)
        length = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))
        self.assertAlmostEqual(length, _grid_distance((0, 0), (9, 4), dx=5.0, dy=0.1))

    def test_short_paths(self):
        axis = np.arange(self.size, dtype=float)
        for smooth in (1, 3):
            # start and end in the same cell
            traj, score = get_path(np.array([5, 5]), np.array([5, 5]), self.landscape, axis, axis, smooth=smooth)
            self.assertTrue(np.array_equal(traj, np.array([[5.0, 5.0]])))
            self.assertEqual(len(score), 1)

            # start and end in adjacent cells
            traj, score = get_path(np.array([5, 5]), np.array([5, 6]), self.landscape, axis, axis, smooth=smooth)
            self.assertTrue(np.array_equal(traj, np.array([[5.0, 5.0], [5.0, 6.0]])))
            self.assertEqual(len(score), 2)

    def test_smoothing_stays_within_path_extent(self):
        axis = np.arange(self.size, dtype=float)
        start = np.array([1, 1])
        goal = np.array([17, 12])
        raw, _ = get_path(start, goal, self.landscape, axis, axis, smooth=1)
        smoothed, _ = get_path(start, goal, self.landscape, axis, axis, smooth=3)
        self.assertEqual(raw.shape, smoothed.shape)
        self.assertTrue(np.all(smoothed.min(axis=0) >= raw.min(axis=0)))
        self.assertTrue(np.all(smoothed.max(axis=0) <= raw.max(axis=0)))
        # an interior point is the average of itself and its two neighbours
        self.assertTrue(np.allclose(smoothed[1:-1], (raw[:-2] + raw[1:-1] + raw[2:]) / 3))

    def test_invalid_parameters(self):
        start = np.array([0, 0])
        goal = np.array([3, 3])
        for smooth in (0, -1, 2.5, "3"):
            with self.assertRaises(ValueError):
                get_path(start, goal, self.landscape, self.xvals, self.yvals, smooth=smooth)

        with self.assertRaises(ValueError):
            get_path(start, goal, self.landscape, self.xvals, self.yvals, steepness=-2)

        with self.assertRaises(ValueError):
            get_path(start, goal, self.landscape, self.xvals, self.yvals, prefer="lowest")


class Test_GetPathAggregate(unittest.TestCase):

    def setUp(self):
        self.size = 20
        self.landscape = random_landscape(self.size, seed=4) * 1000
        self.axis = np.arange(self.size, dtype=float)

    def test_chain_visits_all_waypoints_once(self):
        crd = np.array([[2.2, 3.1], [10.0, 9.0], [16.4, 4.8]])
        path = get_path_aggregate(crd, self.landscape, self.axis, self.axis)

        self.assertTrue(np.allclose(path[0], [2, 3]))
        self.assertTrue(np.allclose(path[-1], [16, 5]))

        # no point is repeated at the junction between two consecutive paths
        steps = np.abs(np.diff(path, axis=0)).sum(axis=1)
        self.assertTrue(np.all(steps > 0))

    def test_chain_length(self):
        crd = np.array([[2, 3], [10, 9], [16, 5]])
        first = get_path(crd[0], crd[1], self.landscape, self.axis, self.axis)[0]
        second = get_path(crd[1], crd[2], self.landscape, self.axis, self.axis)[0]
        path = get_path_aggregate(crd, self.landscape, self.axis, self.axis, input_is_index=True)
        self.assertEqual(len(path), len(first) + len(second) - 1)

    def test_settings_are_forwarded(self):
        crd = np.array([[2, 3], [16, 12]])
        for steepness, prefer in ((0.0, "low"), (6.0, "low"), (6.0, "high")):
            expected = get_path(crd[0], crd[1], self.landscape, self.axis, self.axis, steepness=steepness, prefer=prefer)[0]
            path = get_path_aggregate(crd, self.landscape, self.axis, self.axis, input_is_index=True,
                                      steepness=steepness, prefer=prefer)
            self.assertTrue(np.array_equal(path, expected))

    def test_less_than_two_waypoints(self):
        crd = np.array([[2.2, 3.1]])
        path = get_path_aggregate(crd, self.landscape, self.axis, self.axis)
        self.assertTrue(np.array_equal(path, crd))


if __name__ == '__main__':
    unittest.main()
