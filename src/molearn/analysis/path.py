import heapq
import numpy as np

"""
.. module:: path
   :synopsis: Tools for linking waypoints with paths in latent space
"""


class PriorityQueue:
    '''
    Queue for shortest path algorithms.
    
    :meta private:
    '''

    def __init__(self):
        self.elements = []

    def empty(self):
        '''
        :return: True if the priority queue contains no element
        '''
        return len(self.elements) == 0

    def put(self, item, priority):
        '''
        add element in priority queue.
        
        :param item: item to add in queue
        :param priority: item's priority
        '''
        heapq.heappush(self.elements, (priority, item))

    def get(self):
        '''
        :return: pop top priority element from queue
        '''
        return heapq.heappop(self.elements)[1]

    
def _neighbors(idx, gridshape, flattened=True):
    '''
    :param idx: index of point in a grid. Can be either a flattened index or a 2D coordinate.
    :param gridshape: tuple defining grid shape
    :param flattened: if False, return 2D coordinates, flattened index otherwise (default) 
    :return: coordinates of gridpoints adjacent to a given point in a grid
    '''

    if isinstance(idx, (int, np.integer)):
        idx = np.unravel_index(idx, gridshape)
    else:
        try:
            is_2d = len(idx) == 2
        except TypeError:
            raise ValueError("idx should be either integer or an iterable")

        if not is_2d:
            raise ValueError("Expecting 2D coordinates")

    # generate neighbour list
    n = []
    for x in range(idx[0]-1, idx[0]+2, 1):
        for y in range(idx[1]-1, idx[1]+2, 1):

            if x==idx[0] and y==idx[1]:
                continue

            # apply boundary conditions
            if x>=gridshape[0] or y>=gridshape[1]:
                continue

            if x<0 or y<0:
                continue

            if flattened:
                n.append(np.ravel_multi_index(np.array([x, y]), gridshape))
            else:
                n.append([x, y])

    return np.array(n)

    
def _rank_normalise(landscape):
    '''
    Replace each value of a landscape by its rank, scaled between 0 (lowest
    value) and 1 (highest value). Equal values share the mean of their ranks.
    The outcome is unaffected by the units, the offset, and the presence of
    extreme values in the landscape.

    :param numpy.array landscape: 2D landscape
    :return: 2D array with the same shape as landscape. Cells holding no number (NaN) are returned as NaN.
    '''

    flat = np.asarray(landscape, dtype=float).ravel()
    valid = np.isfinite(flat)
    normalised = np.full(len(flat), np.nan)

    values = flat[valid]
    if len(values) == 0:
        return normalised.reshape(np.shape(landscape))

    # rank of each value, with equal values sharing the mean of their ranks
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    unique_values, inverse = np.unique(values, return_inverse=True)
    mean_ranks = np.bincount(inverse, weights=ranks) / np.bincount(inverse)
    ranks = mean_ranks[inverse]

    if len(values) > 1:
        normalised[valid] = ranks / (len(values) - 1)
    else:
        normalised[valid] = 0.0

    return normalised.reshape(np.shape(landscape))


def _cell_weights(landscape, steepness=2.0, prefer="low"):
    '''
    Weight of each cell of a landscape, i.e. the cost per unit length of a
    path crossing it. The weight is exp(steepness * r), where r is the rank
    of the cell scaled between 0 and 1 (see :func:`_rank_normalise`), counted
    from the preferred end of the values.

    :param numpy.array landscape: 2D landscape
    :param float steepness: how much more it costs to cross a cell with unfavourable value. If 0, all cells cost the same.
    :param str prefer: "low" if paths should follow low values of the landscape (default), "high" if they should follow high ones
    :return: 2D array with the same shape as landscape. Cells holding no number (NaN) get the highest weight.
    '''

    if prefer not in ("low", "high"):
        raise ValueError(f"prefer should be either 'low' or 'high', {prefer} found")

    try:
        steepness = float(steepness)
    except (TypeError, ValueError):
        raise ValueError("steepness should be a number >=0")

    if not steepness >= 0:
        raise ValueError("steepness should be a number >=0")

    normalised = _rank_normalise(landscape)
    if prefer == "high":
        normalised = 1.0 - normalised

    # cells without a value are the least favourable
    normalised[np.isnan(normalised)] = 1.0

    return np.exp(steepness * normalised)


def _grid_distance(pt1, pt2, dx=1.0, dy=1.0):
    '''
    :param pt1: 2D index of a grid cell
    :param pt2: 2D index of a grid cell
    :param float dx: grid spacing along the first axis
    :param float dy: grid spacing along the second axis
    :return: length of the shortest chain of steps between neighbouring cells connecting pt1 to pt2
    '''

    nx = abs(int(pt1[0]) - int(pt2[0]))
    ny = abs(int(pt1[1]) - int(pt2[1]))
    diagonal = min(nx, ny)

    return diagonal * np.hypot(dx, dy) + (nx - diagonal) * dx + (ny - diagonal) * dy

    
# steps for which a length is stored, as (step along the first axis, step along the second axis).
# A step in the opposite direction has the same length, and is looked up from the cell it leads to.
_STORED_STEPS = ((1, 0), (0, 1), (1, 1), (1, -1))


def _step_length(pt1, pt2, dx=1.0, dy=1.0, step_lengths=None):
    '''
    :param pt1: 2D index of a grid cell
    :param pt2: 2D index of a neighbouring grid cell
    :param float dx: grid spacing along the first axis
    :param float dy: grid spacing along the second axis
    :param numpy.array step_lengths: if None, the length is the distance between the two cells. Otherwise, array with the length of the steps between neighbouring cells (see :func:`get_path`), from which the length is read.
    :return: length of the step between the two cells
    '''

    if step_lengths is None:
        return _grid_distance(pt1, pt2, dx, dy)

    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])

    # a step is stored at the cell it leaves along the positive direction of the first axis (or of the second, if it stays on the first)
    if x2 < x1 or (x2 == x1 and y2 < y1):
        x1, y1, x2, y2 = x2, y2, x1, y1

    k = _STORED_STEPS.index((x2 - x1, y2 - y1))
    return float(step_lengths[x1, y1, k])


def _check_step_lengths(step_lengths, gridshape, dx=1.0, dy=1.0):
    '''
    :param numpy.array step_lengths: array with the length of the steps between neighbouring cells (see :func:`get_path`)
    :param tuple gridshape: shape of the 2D landscape the lengths refer to
    :param float dx: grid spacing along the first axis
    :param float dy: grid spacing along the second axis
    :return: step lengths as an array of floats, and the smallest ratio between the length of a step and the distance between the two cells it connects
    :raises ValueError: if the shape of the array does not match that of the landscape, or a step between two cells of the grid has no valid length
    '''

    step_lengths = np.asarray(step_lengths, dtype=float)
    expected_shape = (gridshape[0], gridshape[1], len(_STORED_STEPS))
    if step_lengths.shape != expected_shape:
        raise ValueError(f"step_lengths should have shape {expected_shape}, {step_lengths.shape} found")

    ratios = []
    for k, (sx, sy) in enumerate(_STORED_STEPS):
        # cells from which this step leads to a cell within the grid
        x_end = gridshape[0] - sx
        if sy < 0:
            y_start, y_end = -sy, gridshape[1]
        else:
            y_start, y_end = 0, gridshape[1] - sy

        lengths = step_lengths[:x_end, y_start:y_end, k]
        if lengths.size == 0:
            continue

        if not np.all(np.isfinite(lengths)) or np.any(lengths < 0):
            raise ValueError("step_lengths should hold a number >=0 for every step between two cells of the grid")

        ratios.append(np.min(lengths) / np.hypot(sx * dx, sy * dy))

    if len(ratios) == 0:
        return step_lengths, 1.0

    return step_lengths, float(np.min(ratios))


def _astar(start_2d, goal_2d, in_graph, steepness=2.0, prefer="low", dx=1.0, dy=1.0, step_lengths=None):
    '''
    A* algorithm, find the lowest cost path connecting two points in a landscape.

    The cost of a step between two neighbouring cells is its length, times
    the mean weight of the two cells (see :func:`_cell_weights`). The search
    is guided by the cost of the shortest conceivable path to the goal, i.e.
    its length (see :func:`_grid_distance`) times the lowest weight in the
    landscape. This never exceeds the actual cost of reaching the goal, so
    that the path returned is the lowest cost one.

    By default the length of a step is the distance between the two cells.
    If step lengths are given, they are used instead (see
    :func:`_step_length`), and the shortest conceivable path to the goal is
    scaled by the smallest ratio between the length of a step and the
    distance it covers, so that it still never exceeds the actual cost.
    
    :param start_2d: starting point, as index on the 2D landscape
    :param goal_2d: end point, as index on the 2D landscape
    :param in_graph: 2D landscape
    :param float steepness: how much more it costs to cross a cell with unfavourable value. If 0, the shortest path is returned.
    :param str prefer: "low" if the path should follow low values of the landscape (default), "high" if it should follow high ones
    :param float dx: grid spacing along the first axis
    :param float dy: grid spacing along the second axis
    :param numpy.array step_lengths: if None (default), step lengths are distances on the grid. Otherwise, array with the length of the steps between neighbouring cells (see :func:`get_path`).
    :return: connectivity dictionary (flattened index of each visited cell, pointing at the cell it was reached from), and dictionary of the cost of reaching each visited cell
    '''
    
    weights = _cell_weights(in_graph, steepness, prefer)
    min_weight = np.min(weights)
    graphshape = weights.shape

    if step_lengths is None:
        min_length_ratio = 1.0
    else:
        step_lengths, min_length_ratio = _check_step_lengths(step_lengths, graphshape, dx, dy)

    start = int(np.ravel_multi_index(start_2d, graphshape))
    goal = int(np.ravel_multi_index(goal_2d, graphshape))
    goal_2d = np.unravel_index(goal, graphshape)
    
    frontier = PriorityQueue()
    frontier.put(start, 0)
    came_from = {}
    cost_so_far = {}
    came_from[start] = start
    cost_so_far[start] = 0

    while not frontier.empty():
        current = frontier.get()

        if current == goal:
            break

        current_2d = np.unravel_index(current, graphshape)

        for thenext in _neighbors(current, graphshape, True):

            thenext = int(thenext)
            thenext_2d = np.unravel_index(thenext, graphshape)

            step_length = _step_length(current_2d, thenext_2d, dx, dy, step_lengths)
            step_cost = step_length * 0.5 * (weights[current_2d] + weights[thenext_2d])
            new_cost = cost_so_far[current] + step_cost

            if (thenext not in cost_so_far) or (new_cost < cost_so_far[thenext]):
                cost_so_far[thenext] = new_cost
                h = min_weight * min_length_ratio * _grid_distance(thenext_2d, goal_2d, dx, dy)
                frontier.put(thenext, new_cost + h)
                came_from[thenext] = current

    return came_from, cost_so_far


def _smooth_path(traj, smooth):
    '''
    Running average of a path. Start and end point are left unaltered, and the
    averaging window shrinks symmetrically when approaching them.

    :param numpy.array traj: Nx2 array of coordinates
    :param int smooth: size of kernel for running average (an even size is treated as the next odd one)
    :return: Nx2 array of coordinates
    '''

    half = smooth // 2
    traj_smooth = traj.copy()
    for i in range(1, len(traj)-1):
        # number of points available on either side of point i
        width = min(half, i, len(traj)-1-i)
        traj_smooth[i] = np.mean(traj[i-width:i+width+1], axis=0)

    return traj_smooth


def _grid_spacing(vals):
    '''
    :param numpy.array vals: regularly spaced values along one axis of a grid
    :return: spacing between consecutive values (1 if a single value is available)
    '''

    if len(vals) < 2:
        return 1.0

    return float(abs(vals[1] - vals[0]))


def get_path(idx_start, idx_end, landscape, xvals, yvals, smooth=3, steepness=2.0, prefer="low", step_lengths=None):
    '''
    Find the lowest cost path between two points on a weighted grid.
    The path includes both its start and its end point.

    The cost of a path grows with its length, and with how unfavourable the
    cells it crosses are. Cells are compared via the rank of their value in
    the landscape, so that the same steepness has a comparable effect on
    landscapes with different units, ranges, or extreme values.

    By default the length of a path is measured in the units of the grid
    axes. If step lengths are given (e.g. the structural change between
    neighbouring cells, see :func:`pullback_step_lengths`), the length of a
    path is the sum of those of its steps instead. With steepness 0, the path
    is then the shortest one among those stepping between neighbouring grid
    cells, i.e. an approximation of a geodesic limited by the resolution of
    the grid and by the eight directions a step can take.
    
    :param idx_start: index on a 2D grid, as start point for a path
    :param idx_end: index on a 2D grid, as end point for a path
    :param numpy.array landscape: 2D grid, indexed as landscape[x, y]
    :param numpy.array xvals: x-axis values, to yield actual coordinates
    :param numpy.array yvals: y-axis values, to yield actual coordinates
    :param int smooth: size of kernel for running average (must be >=1, default 3)
    :param float steepness: how much a path should deviate from the shortest route to cross favourable cells (must be >=0, default 2). If 0 the shortest path is returned, and the larger the value, the longer the detours accepted.
    :param str prefer: "low" if the path should follow low values of the landscape (default), "high" if it should follow high ones
    :param numpy.array step_lengths: if None (default), lengths are measured in the units of the grid axes. Otherwise, array of shape (len(xvals), len(yvals), 4), where step_lengths[x, y] holds the length of the steps from cell [x, y] to cells [x+1, y], [x, y+1], [x+1, y+1] and [x+1, y-1]. Steps leading outside the grid are ignored.
    :return: array of 2D coordinates, and array with the value on landscape of the grid cell associated with each
    '''

    if not isinstance(smooth, (int, np.integer)) or smooth<1:
        raise ValueError("Smooth parameter should be an integer number >=1")

    # get raw A* data
    mypath, mycost = _astar(idx_start, idx_end, landscape, steepness=steepness, prefer=prefer,
                            dx=_grid_spacing(xvals), dy=_grid_spacing(yvals), step_lengths=step_lengths)

    idx_flat = int(np.ravel_multi_index(idx_end, landscape.shape))
    if idx_flat not in mypath:
        raise ValueError("No path found between start and end point")

    # walk back from end point to start point (which points at itself)
    path_flat = [idx_flat]
    while mypath[idx_flat] != idx_flat:
        idx_flat = mypath[idx_flat]
        path_flat.append(idx_flat)

    path_flat.reverse()

    # extract coordinates and landscape values along the path
    coords = []
    score = []
    for idx_flat in path_flat:
        crd = np.unravel_index(idx_flat, landscape.shape)
        coords.append([xvals[crd[0]], yvals[crd[1]]])
        score.append(landscape[crd[0], crd[1]])

    traj = np.array(coords, dtype=float)
    score = np.array(score)

    if smooth == 1:
        return traj, score

    return _smooth_path(traj, smooth), score


def get_point_index(crd, xvals, yvals):
    '''
    Extract index (of 2D surface) closest to a given real value coordinate
    
    :param numpy.array/list crd: coordinate
    :param numpy.array xvals: x-axis of surface
    :param numpy.array yvals: y-axis of surface
    :return: 1D array with x,y coordinates
    '''

    my_x = np.argmin(np.abs(xvals - crd[0]))
    my_y = np.argmin(np.abs(yvals - crd[1]))
    return np.array([my_x, my_y])


def get_path_aggregate(crd, landscape, xvals, yvals, input_is_index=False, steepness=2.0, prefer="low", step_lengths=None):
    '''
    Create a chain of lowest cost paths via given waypoints.
    The chain starts on the grid cell of the first waypoint, ends on that of
    the last one, and passes through that of every waypoint in between once.
    
    :param numpy.array crd: waypoints coordinates (Nx2 array)
    :param numpy.array landscape: 2D grid, indexed as landscape[x, y]
    :param numpy.array xvals: x-axis values, to yield actual coordinates
    :param numpy.array yvals: y-axis values, to yield actual coordinates
    :param bool input_is_index: if False, assume crd contains actual coordinates, graph indexing otherwise
    :param float steepness: how much a path should deviate from the shortest route to cross favourable cells (see :func:`get_path`)
    :param str prefer: "low" if the path should follow low values of the landscape (default), "high" if it should follow high ones
    :param numpy.array step_lengths: if None (default), lengths are measured in the units of the grid axes, otherwise they are the sum of the given lengths of the steps between neighbouring cells (see :func:`get_path`)
    :return: array of 2D coordinates
    '''
    
    if len(crd)<2:
        return crd
    
    crd2 = []
    for i in range(1, len(crd)):

        if not input_is_index:
            idx_start = get_point_index(crd[i-1], xvals, yvals)
            idx_end = get_point_index(crd[i], xvals, yvals)      
        else:
            idx_start = crd[i-1]
            idx_end = crd[i]
        
        crdtmp = get_path(idx_start, idx_end, landscape, xvals, yvals,
                          steepness=steepness, prefer=prefer, step_lengths=step_lengths)[0]

        # the start of a path is the end of the previous one
        if i > 1:
            crdtmp = crdtmp[1:]

        crd2.extend(list(crdtmp))
        
    crd = np.array(crd2)
    return crd


def oversample(crd, pts=10):
    '''
    Add extra equally spaced points between a list of points.
    
    :param numpy.array crd: Nx2 numpy array with latent space coordinates
    :param int pts: number of extra points to add in each interval
    :return: Mx2 numpy array, with M>=N.
    ''' 
    
    pts += 1
    steps = np.linspace(1./pts, 1, pts)
    pts = [crd[0]]
    for i in range(1, crd.shape[0]):
        for j in steps:
            newpt = crd[i-1] + (crd[i]-crd[i-1])*j
            pts.append(newpt)

    return np.array(pts)


def _decoder_dm_fn(network, n_atoms):
    '''
    Build h(z) = flat upper-triangle pairwise distance matrix of decode(z), scaled by 1/sqrt(n_DM) so ||h(z_i) - h(z_j)|| equals dRMSD in the decoder's coordinate units.

    :param network: autoencoder network exposing decode(z)
    :param int n_atoms: number of atoms to take from decoder output
    :return: callable h(z) with autograd-safe pairwise distances
    '''
    import torch

    scale = float(n_atoms * (n_atoms - 1) // 2) ** -0.5

    def h(z):
        coords = network.decode(z)[:, :n_atoms, :]
        gram = torch.matmul(coords, coords.transpose(-1, -2))
        diag = torch.diagonal(gram, dim1=-2, dim2=-1)
        dm_sq = diag.unsqueeze(-1) + diag.unsqueeze(-2) - 2.0 * gram
        dm = torch.sqrt(torch.clamp(dm_sq, min=1e-12))
        iu = torch.triu_indices(n_atoms, n_atoms, offset=1, device=coords.device)
        return dm[..., iu[0], iu[1]] * scale

    return h


def _decoder_n_atoms(network, latent_dim, device):
    '''
    :param network: autoencoder network exposing decode(z)
    :param int latent_dim: number of dimensions of the latent space
    :param device: device the network is on
    :return: number of atoms returned by the decoder
    '''
    import torch

    with torch.no_grad():
        probe = torch.zeros(1, latent_dim, device=device)
        n_atoms = network.decode(probe).shape[1]

    return n_atoms


def _pair_distances_fn(n_atoms, device):
    '''
    :param int n_atoms: number of atoms of the structures
    :param device: device the structures are on
    :return: callable returning, for coordinates of shape [B, n_atoms, 3], the distances between all pairs of atoms (shape [B, n_atoms*(n_atoms-1)/2]), scaled so that the norm of the difference between two of its rows is the dRMSD between the two structures
    '''
    import torch

    pairs = torch.triu_indices(n_atoms, n_atoms, offset=1, device=device)
    scale = float(pairs.shape[1]) ** -0.5

    def pair_distances(coords):
        dm = torch.cdist(coords, coords)
        return dm[:, pairs[0], pairs[1]] * scale

    return pair_distances


def _grid_step_lengths(nx, ny, column_batches, stdval=1.0, progress=None):
    '''
    :param int nx: number of cells along the first axis of the grid
    :param int ny: number of cells along the second axis of the grid
    :param column_batches: callable taking the index x of a column of the grid, and yielding the pair distances (see :func:`_pair_distances_fn`) of the structures of cells [x, 0] to [x, ny-1], in order, in batches of any size
    :param float stdval: scale applied to the lengths
    :param progress: if not None, callable called as progress(done, total) each time a column of the grid is completed
    :return: array of shape (nx, ny, 4), see :func:`pullback_step_lengths`
    '''

    def distance(features1, features2):
        return float((features1 - features2).norm()) * float(stdval)

    lengths = np.full((nx, ny, len(_STORED_STEPS)), np.nan)

    # the grid is crossed one column (fixed x) at a time. previous[y] holds the
    # pair distances of cell [x-1, y], until cell [x, y+1] is done with it and
    # those of cell [x, y] take its place, so that a single column is kept in memory.
    previous = [None] * ny
    for x in range(nx):
        below = None  # pair distances of cell [x, y-1]
        y = 0
        for batch in column_batches(x):
            for current in batch:
                if y > 0:
                    lengths[x, y-1, 1] = distance(below, current)

                if x > 0:
                    lengths[x-1, y, 0] = distance(previous[y], current)
                    if y > 0:
                        lengths[x-1, y-1, 2] = distance(previous[y-1], current)

                    if y < ny - 1:
                        lengths[x-1, y+1, 3] = distance(previous[y+1], current)

                if y > 0:
                    previous[y-1] = below

                below = current
                y += 1

        previous[ny-1] = below
        if progress is not None:
            progress(x + 1, nx)

    return lengths


def _check_batch_size(batch_size):
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size should be an integer number >=1")


def structure_step_lengths(coords, stdval=1.0, batch_size=8, progress=None):
    '''
    Structural change associated with every step between neighbouring cells
    of a grid, i.e. the dRMSD between the structures associated with the two
    cells. As :func:`pullback_step_lengths`, for structures that are already
    available (e.g. decoded beforehand).

    :param coords: array or tensor of shape (nx, ny, n_atoms, 3), where coords[x, y] holds the coordinates of the structure associated with cell [x, y]
    :param float stdval: scale of the coordinates, so that lengths are in Angstrom of dRMSD
    :param int batch_size: number of structures processed at a time
    :param progress: if not None, callable called as progress(done, total) each time a column of the grid is completed
    :return: array of shape (nx, ny, 4), usable as step_lengths in :func:`get_path`. Element [x, y] holds the length of the steps from cell [x, y] to cells [x+1, y], [x, y+1], [x+1, y+1] and [x+1, y-1], and NaN for steps leading outside the grid.
    '''
    import torch

    _check_batch_size(batch_size)
    if len(coords.shape) != 4 or coords.shape[3] != 3:
        raise ValueError(f"coords should have shape (nx, ny, n_atoms, 3), {tuple(coords.shape)} found")

    nx, ny, n_atoms = coords.shape[0], coords.shape[1], coords.shape[2]
    if isinstance(coords, torch.Tensor):
        device = coords.device
    else:
        device = torch.device("cpu")

    pair_distances = _pair_distances_fn(n_atoms, device)

    def column_batches(x):
        for start in range(0, ny, batch_size):
            batch = torch.as_tensor(coords[x, start:start+batch_size], dtype=torch.float32, device=device)
            with torch.no_grad():
                yield pair_distances(batch)

    return _grid_step_lengths(nx, ny, column_batches, stdval=stdval, progress=progress)


def pullback_step_lengths(xvals, yvals, network, stdval=1.0, n_atoms=None, batch_size=8, progress=None):
    '''
    Structural change associated with every step between neighbouring cells
    of a grid in a 2D latent space, i.e. the dRMSD between the structures
    decoded at the two cells. This is the length the pull-back metric of the
    decoder assigns to the step, without assuming that the metric is constant
    along it. If the structures are already decoded,
    :func:`structure_step_lengths` avoids decoding them again.

    :param numpy.array xvals: x-axis values of the grid
    :param numpy.array yvals: y-axis values of the grid
    :param network: autoencoder network exposing decode(z)
    :param float stdval: coordinate standardisation scale, so that lengths are in Angstrom of dRMSD
    :param int n_atoms: number of atoms to take from decoder output. If None, all atoms returned by the decoder are taken. A decoder may return more atoms than the molecule has (e.g. foldingnet), in which case the number of atoms of the molecule should be given.
    :param int batch_size: number of structures decoded at a time
    :param progress: if not None, callable called as progress(done, total) each time a column of the grid is completed
    :return: array of shape (len(xvals), len(yvals), 4), usable as step_lengths in :func:`get_path`. Element [x, y] holds the length of the steps from cell [x, y] to cells [x+1, y], [x, y+1], [x+1, y+1] and [x+1, y-1], and NaN for steps leading outside the grid.
    '''
    import torch

    _check_batch_size(batch_size)

    xvals = np.asarray(xvals, dtype=float)
    yvals = np.asarray(yvals, dtype=float)
    nx = len(xvals)
    ny = len(yvals)

    device = next(network.parameters()).device
    network.eval()
    if n_atoms is None:
        n_atoms = _decoder_n_atoms(network, 2, device)

    pair_distances = _pair_distances_fn(n_atoms, device)

    def column_batches(x):
        for start in range(0, ny, batch_size):
            y_batch = yvals[start:start+batch_size]
            crd = np.stack([np.full(len(y_batch), xvals[x]), y_batch], axis=1)
            with torch.no_grad():
                decoded = network.decode(torch.as_tensor(crd, dtype=torch.float32, device=device))
                yield pair_distances(decoded[:, :n_atoms, :])

    return _grid_step_lengths(nx, ny, column_batches, stdval=stdval, progress=progress)


def pullback_oversample(crd, pts, network, stdval=1.0, n_atoms=None, n_quad=64):
    '''
    Add extra points between waypoints, spaced by decoder pull-back arc length instead of Euclidean latent distance.
    
    :param numpy.array crd: Nx2 numpy array with latent space coordinates
    :param int pts: number of extra points to add in each interval
    :param network: autoencoder network exposing decode(z)
    :param float stdval: coordinate standardisation scale; multiplies arc length so it lands in Angstrom of dRMSD
    :param int n_atoms: number of atoms to take from decoder output. If None, all atoms returned by the decoder are taken. A decoder may return more atoms than the molecule has (e.g. foldingnet), in which case the number of atoms of the molecule should be given, so that the extra ones do not contribute to the arc length.
    :param int n_quad: trapezoid nodes for arc length integration
    :return: Mx2 numpy array, with M>=N.
    '''
    import torch
    try:
        from torch.func import jvp
    except ImportError:
        from torch.autograd.functional import jvp

    device = next(network.parameters()).device
    network.eval()
    if n_atoms is None:
        n_atoms = _decoder_n_atoms(network, crd.shape[1], device)

    h = _decoder_dm_fn(network, n_atoms)

    t_dense = torch.linspace(0.0, 1.0, n_quad, device=device)
    out = [crd[0]]
    for i in range(1, crd.shape[0]):
        z0 = torch.as_tensor(crd[i-1], dtype=torch.float32, device=device)
        dz = torch.as_tensor(crd[i] - crd[i-1], dtype=torch.float32, device=device)
        speeds = []
        for t in t_dense:
            point = (z0 + t * dz).unsqueeze(0)
            tangent = dz.unsqueeze(0)
            speeds.append(jvp(h, (point,), (tangent,))[1].detach().norm(dim=-1).squeeze(0))
        speeds = torch.stack(speeds).double() * float(stdval)
        dt = 1.0 / (n_quad - 1)
        s = torch.cat([torch.zeros(1, device=device, dtype=torch.float64),
                       torch.cumsum(0.5 * (speeds[1:] + speeds[:-1]) * dt, dim=0)])
        L = s[-1].item()
        targets = np.linspace(L / (pts + 1), L, pts + 1)
        t_hit = np.interp(targets, s.cpu().numpy(), t_dense.cpu().numpy())
        for t in t_hit:
            out.append(crd[i-1] + (crd[i] - crd[i-1]) * float(t))

    return np.array(out)
