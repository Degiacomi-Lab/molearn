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

    
def _astar(start_2d, goal_2d, in_graph, steepness=2.0, prefer="low", dx=1.0, dy=1.0):
    '''
    A* algorithm, find the lowest cost path connecting two points in a landscape.

    The cost of a step between two neighbouring cells is its length, times
    the mean weight of the two cells (see :func:`_cell_weights`). The search
    is guided by the cost of the shortest conceivable path to the goal, i.e.
    its length (see :func:`_grid_distance`) times the lowest weight in the
    landscape. This never exceeds the actual cost of reaching the goal, so
    that the path returned is the lowest cost one.
    
    :param start_2d: starting point, as index on the 2D landscape
    :param goal_2d: end point, as index on the 2D landscape
    :param in_graph: 2D landscape
    :param float steepness: how much more it costs to cross a cell with unfavourable value. If 0, the shortest path is returned.
    :param str prefer: "low" if the path should follow low values of the landscape (default), "high" if it should follow high ones
    :param float dx: grid spacing along the first axis
    :param float dy: grid spacing along the second axis
    :return: connectivity dictionary (flattened index of each visited cell, pointing at the cell it was reached from), and dictionary of the cost of reaching each visited cell
    '''
    
    weights = _cell_weights(in_graph, steepness, prefer)
    min_weight = np.min(weights)
    graphshape = weights.shape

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

            step_length = _grid_distance(current_2d, thenext_2d, dx, dy)
            step_cost = step_length * 0.5 * (weights[current_2d] + weights[thenext_2d])
            new_cost = cost_so_far[current] + step_cost

            if (thenext not in cost_so_far) or (new_cost < cost_so_far[thenext]):
                cost_so_far[thenext] = new_cost
                h = min_weight * _grid_distance(thenext_2d, goal_2d, dx, dy)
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


def get_path(idx_start, idx_end, landscape, xvals, yvals, smooth=3, steepness=2.0, prefer="low"):
    '''
    Find the lowest cost path between two points on a weighted grid.
    The path includes both its start and its end point.

    The cost of a path grows with its length, and with how unfavourable the
    cells it crosses are. Cells are compared via the rank of their value in
    the landscape, so that the same steepness has a comparable effect on
    landscapes with different units, ranges, or extreme values.
    
    :param idx_start: index on a 2D grid, as start point for a path
    :param idx_end: index on a 2D grid, as end point for a path
    :param numpy.array landscape: 2D grid, indexed as landscape[x, y]
    :param numpy.array xvals: x-axis values, to yield actual coordinates
    :param numpy.array yvals: y-axis values, to yield actual coordinates
    :param int smooth: size of kernel for running average (must be >=1, default 3)
    :param float steepness: how much a path should deviate from the shortest route to cross favourable cells (must be >=0, default 2). If 0 the shortest path is returned, and the larger the value, the longer the detours accepted.
    :param str prefer: "low" if the path should follow low values of the landscape (default), "high" if it should follow high ones
    :return: array of 2D coordinates, and array with the value on landscape of the grid cell associated with each
    '''

    if not isinstance(smooth, (int, np.integer)) or smooth<1:
        raise ValueError("Smooth parameter should be an integer number >=1")

    # get raw A* data
    mypath, mycost = _astar(idx_start, idx_end, landscape, steepness=steepness, prefer=prefer,
                            dx=_grid_spacing(xvals), dy=_grid_spacing(yvals))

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


def get_path_aggregate(crd, landscape, xvals, yvals, input_is_index=False, steepness=2.0, prefer="low"):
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
                          steepness=steepness, prefer=prefer)[0]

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


def pullback_oversample(crd, pts, network, stdval=1.0, n_atoms=None, n_quad=64):
    '''
    Add extra points between waypoints, spaced by decoder pull-back arc length instead of Euclidean latent distance.
    
    :param numpy.array crd: Nx2 numpy array with latent space coordinates
    :param int pts: number of extra points to add in each interval
    :param network: autoencoder network exposing decode(z)
    :param float stdval: coordinate standardisation scale; multiplies arc length so it lands in Angstrom of dRMSD
    :param int n_atoms: number of atoms to take from decoder output; if None, inferred from a probe decode
    :param int n_quad: trapezoid nodes for arc length integration
    :return: Mx2 numpy array, with M>=N.
    '''
    import torch
    try:
        from torch.func import jvp
    except ImportError:
        from torch.autograd.functional import jvp

    device = next(network.parameters()).device
    if n_atoms is None:
        probe = torch.zeros(1, crd.shape[1], device=device)
        n_atoms = network.decode(probe).shape[1]
    h = _decoder_dm_fn(network, n_atoms)
    network.eval()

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
