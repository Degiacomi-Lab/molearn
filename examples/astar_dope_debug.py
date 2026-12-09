"""
Debugging aid for the A* path search (molearn.analysis.path).

A DOPE score surface is calculated on a coarse grid of the latent space of the
foldingnet example model, and saved in a file. Subsequent executions load the
file, so that A* can be run on a real surface within seconds.

A state file for the graphical interface is saved alongside, holding the
analysis object (datasets, network, DOPE surface) and the start and end point
of the path as waypoints. In a Jupyter notebook, it is opened with:

    from molearn.analysis import MolearnGUI
    gui = MolearnGUI()
    gui.load_state("gui_state_dope_30x30.p")

Run from the examples folder:

    python astar_dope_debug.py              # A* on the saved surface (calculated if missing)
    python astar_dope_debug.py --recompute  # calculate the surface anew

By default the path connects the most central structure of the open state to
that of the closed state. Other end points are given as latent space
coordinates, along with a tag added to the name of the figure and state file:

    python astar_dope_debug.py --start -16.55 1.25 --end -18.14 5.03 --tag ridge
"""

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from molearn.analysis.path import get_path, get_point_index, _rank_normalise

GRID_SIZE = 30
SURFACE_FILE = HERE / f"dope_surface_{GRID_SIZE}x{GRID_SIZE}.npz"
STATE_FILE = HERE / f"gui_state_dope_{GRID_SIZE}x{GRID_SIZE}.p"
SURFACE_KEY = "DOPE_refined"
FIGURE_FILE = HERE / "analysis_foldingnet_figures" / f"astar_path_dope_{GRID_SIZE}x{GRID_SIZE}.png"
STEEPNESS_VALUES = (0.0, 2.0, 8.0)
PATH_COLORS = ("white", "orange", "red")

logger = logging.getLogger("astar_dope_debug")


def build_analysis():
    '''
    Load the datasets and the trained network of the foldingnet example.

    :return: MolearnAnalysis object holding the network and the datasets
    '''

    import torch
    from molearn.data import PDBData
    from molearn.models.foldingnet import AutoEncoder
    from molearn.analysis import MolearnAnalysis

    statistics = json.load(open(HERE / "data_statistics.json"))
    atoms = ["N", "CA", "C", "O", "CB"]

    datasets = {}
    for key, filename in (("train_open", "MurD_open.pdb"),
                          ("train_closed", "MurD_closed.pdb"),
                          ("test_trans", "MurD_closed_apo.pdb")):
        logger.info(f"loading {filename}")
        data = PDBData(filename=[str(HERE / "data" / filename)], atoms=atoms, fix_terminal=True)
        data.prepare_dataset(mean=statistics["mean"], std=statistics["std"])
        datasets[key] = data

    checkpoint_file = HERE / "foldingnet_checkpoints" / "checkpoint_converged.ckpt"
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    net = AutoEncoder(**checkpoint["network_kwargs"])
    net.load_state_dict(checkpoint["model_state_dict"])

    MA = MolearnAnalysis()
    MA.set_network(net)
    MA.batch_size = 16
    MA.processes = max(1, os.cpu_count() - 2)
    for key, data in datasets.items():
        MA.set_dataset(data=data, key=key)

    return MA


def compute_surface(MA):
    '''
    Calculate the refined DOPE score of the structures decoded from a grid of
    latent space coordinates, and save it along with the grid axes and the
    latent space coordinates of the datasets.

    :param MA: MolearnAnalysis object, as returned by :func:`build_analysis`
    :return: dictionary with the content of the saved file
    '''

    MA.setup_grid(samples=GRID_SIZE)
    logger.info(f"calculating DOPE score of {GRID_SIZE * GRID_SIZE} structures on {MA.processes} processes")
    surface, xvals, yvals = MA.scan_dope(key=SURFACE_KEY, refine=True)

    content = {"surface": np.asarray(surface), "xvals": np.asarray(xvals), "yvals": np.asarray(yvals)}
    for key in ("train_open", "train_closed", "test_trans"):
        content[f"encoded_{key}"] = MA.get_encoded(key).cpu().numpy().reshape(-1, 2)

    np.savez(SURFACE_FILE, **content)
    logger.info(f"surface saved in {SURFACE_FILE}")

    return content


def load_surface():
    '''
    :return: dictionary with the DOPE surface (indexed as surface[y, x]), the grid axes (xvals, yvals), and the latent space coordinates of each dataset (encoded_*)
    '''

    logger.info(f"loading surface from {SURFACE_FILE}")
    with np.load(SURFACE_FILE) as data:
        return {key: data[key] for key in data.files}


def save_gui_state(MA, content, waypoints, fname):
    '''
    Save a state file readable by MolearnGUI.load_state, holding the analysis
    object with the DOPE surface, and a list of waypoints.

    :param MA: MolearnAnalysis object, as returned by :func:`build_analysis`
    :param dict content: DOPE surface and grid axes, as returned by :func:`load_surface`
    :param numpy.array waypoints: Nx2 array of latent space coordinates
    :param fname: name of the state file to write
    '''

    # an analysis object which did not calculate the surface receives the saved one
    if SURFACE_KEY not in MA.surfaces:
        MA.setup_grid(samples=GRID_SIZE)
        same_x = np.allclose(MA.xvals, content["xvals"], rtol=0, atol=1e-4)
        same_y = np.allclose(MA.yvals, content["yvals"], rtol=0, atol=1e-4)
        if not (same_x and same_y):
            raise ValueError(f"the grid of {SURFACE_FILE.name} differs from that of the analysis object, run with --recompute")

        MA.xvals = content["xvals"]
        MA.yvals = content["yvals"]
        MA.surfaces[SURFACE_KEY] = content["surface"]

    # same file content as MolearnGUI.save_state
    with open(fname, "wb") as f:
        pickle.dump((MA, np.asarray(waypoints, dtype=float)), f)

    logger.info(f"GUI state saved in {fname}")


def most_central_point(points):
    '''
    :param numpy.array points: Nx2 array of coordinates
    :return: the point closest to the mean of all points
    '''

    distances = np.linalg.norm(points - points.mean(axis=0), axis=1)
    return points[np.argmin(distances)]


def path_length(traj):
    '''
    :param numpy.array traj: Nx2 array of coordinates
    :return: sum of the distances between consecutive points
    '''

    if len(traj) < 2:
        return 0.0

    return float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recompute", action="store_true", help="calculate the DOPE surface even if a saved one is available")
    parser.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="latent space coordinates of the start point (default: most central open structure)")
    parser.add_argument("--end", nargs=2, type=float, metavar=("X", "Y"), help="latent space coordinates of the end point (default: most central closed structure)")
    parser.add_argument("--tag", default="", help="text added to the name of the figure and of the state file")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    MA = None
    if SURFACE_FILE.exists() and not args.recompute:
        content = load_surface()
    else:
        MA = build_analysis()
        content = compute_surface(MA)

    surface = content["surface"]
    xvals = content["xvals"]
    yvals = content["yvals"]

    # the surface is stored as [y, x], whereas get_path indexes its landscape as [x, y]
    landscape = surface.T
    ranks = _rank_normalise(landscape)

    if args.start is None:
        start = most_central_point(content["encoded_train_open"])
    else:
        start = np.array(args.start)

    if args.end is None:
        end = most_central_point(content["encoded_train_closed"])
    else:
        end = np.array(args.end)

    if args.tag == "":
        figure_file = FIGURE_FILE
        state_file = STATE_FILE
    else:
        figure_file = FIGURE_FILE.with_name(f"{FIGURE_FILE.stem}_{args.tag}{FIGURE_FILE.suffix}")
        state_file = STATE_FILE.with_name(f"{STATE_FILE.stem}_{args.tag}{STATE_FILE.suffix}")

    idx_start = get_point_index(start, xvals, yvals)
    idx_end = get_point_index(end, xvals, yvals)
    logger.info(f"start: latent {start}, grid cell {idx_start}, rank {ranks[idx_start[0], idx_start[1]]:.3f}")
    logger.info(f"end: latent {end}, grid cell {idx_end}, rank {ranks[idx_end[0], idx_end[1]]:.3f}")

    # smooth=1 returns the centres of the grid cells crossed, without running average
    paths = []
    for steepness in STEEPNESS_VALUES:
        traj, score = get_path(idx_start, idx_end, landscape, xvals, yvals, smooth=1, steepness=steepness)
        cell_ranks = []
        for point in traj:
            idx = get_point_index(point, xvals, yvals)
            cell_ranks.append(ranks[idx[0], idx[1]])

        paths.append((steepness, traj))
        logger.info(f"steepness {steepness:4.1f}: {len(traj):3d} cells, length {path_length(traj):7.3f}, "
                    f"mean DOPE {np.mean(score):10.1f}, max DOPE {np.max(score):10.1f}, "
                    f"mean rank {np.mean(cell_ranks):.3f}, max rank {np.max(cell_ranks):.3f}")

    fig, ax = plt.subplots(1, 1, figsize=(9, 7))
    mesh = ax.pcolormesh(xvals, yvals, surface, shading="nearest", cmap="viridis",
                         vmax=np.percentile(surface, 80))
    fig.colorbar(mesh, ax=ax, label="DOPE score (refined), clipped at 80th percentile")

    for key, color in (("encoded_train_open", "pink"), ("encoded_train_closed", "lightblue")):
        points = content[key]
        ax.scatter(points[:, 0], points[:, 1], c=color, s=2, alpha=0.15, label=key.replace("encoded_", ""))

    for (steepness, traj), color in zip(paths, PATH_COLORS):
        ax.plot(traj[:, 0], traj[:, 1], "-o", color=color, markersize=4, linewidth=2,
                markeredgecolor="k", markeredgewidth=0.5, label=f"A*, steepness {steepness:g}")

    ax.plot(xvals[idx_start[0]], yvals[idx_start[1]], "o", color="k", markersize=10, label="start")
    ax.plot(xvals[idx_end[0]], yvals[idx_end[1]], "s", color="k", markersize=10, label="end")

    ax.set_xlabel("latent dimension 1")
    ax.set_ylabel("latent dimension 2")
    ax.set_title(f"A* paths on a {GRID_SIZE}x{GRID_SIZE} DOPE surface (markers: grid cells crossed)")
    legend = ax.legend(loc="best", fontsize=8)
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)

    figure_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figure_file, dpi=150)
    logger.info(f"figure saved in {figure_file}")

    # the state file is written along with a new surface, or if missing
    if MA is not None or not state_file.exists():
        if MA is None:
            if STATE_FILE.exists():
                # the analysis object of an available state file is quicker to load than the datasets
                logger.info(f"loading analysis object from {STATE_FILE}")
                with open(STATE_FILE, "rb") as f:
                    MA = pickle.load(f)[0]
            else:
                MA = build_analysis()

        save_gui_state(MA, content, np.array([start, end]), state_file)


if __name__ == "__main__":
    main()
