# Copyright (c) 2021 Venkata K. Ramaswamy, Samuel C. Musson, Chris G. Willcocks, Matteo T. Degiacomi
#
# Molearn is free software ;
# you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation ;
# either version 2 of the License, or (at your option) any later version.
# molearn is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY ;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with molearn ;
# if not, write to the Free Software Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307 USA.
#
# Authors: Matteo Degiacomi, Samuel Musson

from __future__ import annotations
import os
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import torch
import torch.optim
from pathlib import Path
from typing import Dict, Iterable, Tuple, Union

try:
    # from modeller import *
    from modeller.selection import Selection
    from modeller.environ import Environ
    from modeller.scripts import complete_pdb
except Exception as e:
    print("Error importing modeller: ")
    print(e)

try:
    from ..scoring import Parallel_DOPE_Score
except ImportError as e:
    print(
        "Import Error captured while trying to import Parallel_DOPE_Score, it is likely that you dont have Modeller installed"
    )
    print(e)
try:
    from ..scoring import Parallel_Ramachandran_Score
except ImportError as e:
    print(
        "Import Error captured while trying to import Parallel_Ramachandran_Score, it is likely that you dont have cctbx/iotbx installed"
    )
    print(e)
from ..data import PDBData

from ..utils import as_numpy
from .path import structure_step_lengths
from tqdm import tqdm
import warnings

from openmm.app.modeller import Modeller
from openmm.app.forcefield import ForceField
from openmm.app.pdbfile import PDBFile

# from openmm.app import PME
from openmm.app import NoCutoff
from openmm.openmm import VerletIntegrator
from openmm.app.simulation import Simulation
from openmm.unit import picoseconds

warnings.filterwarnings("ignore")


@dataclass
class DatasetBundle:
    dataset: torch.Tensor
    std: torch.Tensor | float
    mean: torch.Tensor | float
    standardise: bool

    def scale(self) -> torch.Tensor:
        return self.dataset * self.std + self.mean

    @property
    def shape(self) -> Tuple[int, int]:
        return self.dataset.shape[1], self.dataset.shape[2]


class MolearnAnalysis:
    """
    This class provides methods dedicated to the quality analysis and structure generation with a trained model.
    """

    def __init__(self, batch_size=1, processes=1):
        self._datasets: Dict[str, DatasetBundle] = {}
        self._encoded = {}
        self._decoded = {}
        self.surfaces = {}
        self.batch_size = batch_size
        self.processes = processes

    def _resolve_dataset(
        self, data: Union[str, PDBData], atomselect: str | Iterable[str]
    ) -> PDBData:
        if isinstance(data, str) and data.lower().endswith(".pdb"):
            pdb_data = PDBData()
            pdb_data.import_pdb(data)
            pdb_data.atomselect(atomselect)
            pdb_data.prepare_dataset()
            return pdb_data
        if isinstance(data, PDBData):
            if not hasattr(data, "dataset"):
                data.prepare_dataset()
            return data
        raise ValueError(
            "Data should be a PDBData object or a string with the path to a PDB file"
        )

    def _ensure_dataset_shape(self, key: str, bundle: DatasetBundle) -> None:
        if not self._datasets:
            return
        ref_key, ref_bundle = next(iter(self._datasets.items()))
        if ref_bundle.shape != bundle.shape:
            raise ValueError(
                f"number of d.o.f differs: {key} has shape {bundle.dataset.shape} while {ref_key} has shape {ref_bundle.dataset.shape}"
            )
        if ref_bundle.standardise != bundle.standardise:
            raise ValueError(
                f"Standardisation mismatch between dataset {key} and reference dataset {ref_key}"
            )

    def _set_metadata(self, data: PDBData, bundle: DatasetBundle) -> None:
        if not hasattr(self, "standardise"):
            self.standardise = bundle.standardise
        if not hasattr(self, "stdval"):
            self.stdval = bundle.std
        if not hasattr(self, "meanval"):
            self.meanval = bundle.mean
        if not hasattr(self, "atoms"):
            self.atoms = data.atoms
        if not hasattr(self, "mol"):
            self.mol = data.frame()
        if not hasattr(self, "n_atoms"):
            self.n_atoms = bundle.dataset.shape[1]
        if not hasattr(self, "indices"):
            self.indices = {k: v.numpy() for k, v in data.indices.items()}
        
        statistic_check = (self.stdval == bundle.std and self.meanval == bundle.mean)
        assert statistic_check, "Datasets have different mean or standard deviation. Have you set correct mean and std to the PDBData?"
        system_check = (self.n_atoms == bundle.dataset.shape[1] and self.atoms == data.atoms)
        assert system_check, "Datasets have different number of atoms or atom types. Have you selected the same atoms?"

        atom_order = [tuple(a) for a in data.get_atominfo()]
        if not hasattr(self, "atom_order"):
            self.atom_order = atom_order
        elif self.atom_order != atom_order:
            i = next((k for k in range(min(len(self.atom_order), len(atom_order)))
                      if self.atom_order[k] != atom_order[k]), 0)
            raise ValueError(
                f"dataset atoms are in a different order from the datasets already "
                f"loaded. First difference at index {i}: expected "
                f"{self.atom_order[i]}, got {atom_order[i]} (each entry is "
                f"[name, resname, resid]).\n"
                f"Index-based analyses (get_inversions, get_bondlengths) would be "
                f"silently wrong. Reorder the coordinates to match, e.g.\n"
                f"    ref = reference_data.get_atominfo()\n"
                f"    pos = {{tuple(a): i for i, a in enumerate(this_data.get_atominfo())}}\n"
                f"    perm = [pos[tuple(a)] for a in ref]\n"
                f"    coords = coords[:, perm]"
            )

    def _prepare_bundle(self, data: PDBData) -> DatasetBundle:
        dataset = data.dataset
        if dataset.ndim != 3:
            raise ValueError(
                f"Expected dataset to have 3 dimensions (batch, atoms, coords). Got {dataset.shape}"
            )
        if dataset.shape[-1] == 3:
            normalized = dataset.float()
        elif dataset.shape[1] == 3:
            normalized = dataset.permute(0, 2, 1).contiguous().float()
        else:
            raise ValueError(
                "Dataset must encode Cartesian coordinates in either the last or second dimension."
            )
        return DatasetBundle(
            dataset=normalized,
            std=data.std,
            mean=data.mean,
            standardise=data.standardise,
        )

    def _batch_slices(self, total: int, batch_size: int) -> Iterable[slice]:
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        for start in range(0, total, batch_size):
            yield slice(start, min(start + batch_size, total))

    def set_network(self, network):
        """
        :param network: a trained neural network defined in :func:`molearn.models <molearn.models>`
        """
        self.network = network
        self.network.eval()
        self.device = next(network.parameters()).device

    def set_dataset(self, key, data, atomselect="protein"):
        """
        :param str key: label to be associated with data
        :param data: :func:`PDBData <molearn.data.PDBData>` object containing atomic coordinates
        :param list/str atomselect: list of atom names to load, or 'protein' to indicate that all atoms are loaded.
        """
        pdb_data = self._resolve_dataset(data, atomselect)
        bundle = self._prepare_bundle(pdb_data)
        self._ensure_dataset_shape(key, bundle)
        self._datasets[key] = bundle
        self._set_metadata(pdb_data, bundle)

    def get_dataset(self, key, scale=False) -> torch.Tensor:
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param bool scale: if True, return the dataset scaled (i.e. with mean and std applied)
        :return: `torch.Tensor` for dataset with the key
        """
        bundle = self._datasets[key]
        return bundle.scale() if scale else bundle.dataset
    
    def get_encoded(self, key, update=False) -> torch.Tensor:
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param bool update: if True, re-encode and overwrite the existing data
        :return: array containing the encoding in latent space of dataset associated with key
        """
        if key not in self._encoded or update:
            if key not in self._datasets:
                raise KeyError(
                    f"key {key} does not exist in internal datasets; call set_dataset or set_encoded first"
                )
            with torch.no_grad():
                dataset = self.get_dataset(key)
                encoded = None
                for slc in tqdm(
                    self._batch_slices(dataset.shape[0], self.batch_size),
                    desc=f"encoding {key}",
                ):
                    z = self.network.encode(dataset[slc].to(self.device)).cpu()
                    if encoded is None:
                        encoded = torch.empty(
                            dataset.shape[0], z.shape[1], dtype=z.dtype
                        )
                    encoded[slc] = z
                self._encoded[key] = encoded

        return self._encoded[key]

    def set_encoded(self, key, coords):
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param coords: coordinates in latent space to be associated with the key.
        """
        self._encoded[key] = torch.tensor(coords).float()

    def get_decoded(self, key, update=False, scale=False) -> torch.Tensor:
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param bool update: if True, re-decode and overwrite the existing data
        :param bool scale: if True, return the dataset scaled (i.e. with mean and std applied)
        :return: `torch.Tensor` for decoded dataset with the key
        """
        if key not in self._decoded or update:
            with torch.no_grad():
                encoded = self.get_encoded(key)
                decoded = None
                for slc in tqdm(
                    self._batch_slices(encoded.shape[0], self.batch_size),
                    desc=f"Decoding {key}",
                ):
                    batch = self.network.decode(encoded[slc].to(self.device))
                    batch = batch[:, : self.n_atoms, :].cpu()
                    if decoded is None:
                        decoded = torch.empty(
                            encoded.shape[0], *batch.shape[1:], dtype=batch.dtype
                        )
                    decoded[slc] = batch
                self._decoded[key] = decoded
        if not scale:
            return self._decoded[key]
        else:
            return self._decoded[key] * self.stdval + self.meanval

    def set_decoded(self, key, structures):
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param structures: `torch.Tensor` containing the decoded structures to be associated with the key.
        """
        self._decoded[key] = structures

    def num_trainable_params(self) -> int:
        """
        :return: number of trainable parameters in the neural network previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_network>`
        """ 
        return sum(p.numel() for p in self.network.parameters() if p.requires_grad)

    def get_error(self, key, align=True) -> np.ndarray:
        """
        Calculate the reconstruction error of a dataset encoded and decoded by a trained neural network.

        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param bool align: if True, the RMSD will be calculated by finding the optimal alignment between structures
        :return: 1D array containing the RMSD between input structures and their encoded-decoded counterparts
        """
        dataset = self.get_dataset(key, scale=True) # [B, n, 3]
        decoded = self.get_decoded(key, scale=True)

        err = []
        m = deepcopy(self.mol)
        for i in range(dataset.shape[0]):
            crd_dataset = as_numpy(dataset[i].unsqueeze(0))
            crd_decoded = as_numpy(decoded[i].unsqueeze(0))
            if align:
                m.coordinates = deepcopy(crd_dataset)
                m.set_current(0)
                m.add_xyz(crd_decoded[0])
                rmsd = m.rmsd(0, 1)
            else:
                # L2 norm in Cartesian coordinates
                rmsd = np.sqrt(
                    np.sum((crd_dataset.flatten() - crd_decoded.flatten()) ** 2)
                    / crd_decoded.shape[1]
                )
            err.append(rmsd)
        return np.array(err)

    def get_atomwise_error(self, key) -> np.ndarray:
        """
        Calculates the per-atom RMSD for an entire dataset of conformations.

        :param key: String identifier used to retrieve specific datasets (e.g., 'test', 'val').
        :return: A 2D numpy array of shape [M, N], where M is the number of frames 
                and N is the number of atoms. Each element [i, j] represents the 
                distance (error) of atom j in frame i.
        """
        dataset = self.get_dataset(key, scale=True) # [B, n, 3]
        decoded = self.get_decoded(key, scale=True)

        err = []
        for i in range(dataset.shape[0]):
            crd_dataset = as_numpy(dataset[i])
            crd_decoded = as_numpy(decoded[i])
            err_i = self.atomwise_rmsd(crd_dataset, crd_decoded)

            err.append(err_i)
        return np.array(err)

    def atomwise_rmsd(self, m1_tensor, m2_tensor) -> np.ndarray:
        """
        Calculate atom-wise RMSD between two [N, 3] numpy arrays.
        
        Uses the Kabsch algorithm to align the two structures. Implementation is similar to biobox's implementation of RMSD:
        https://github.com/Degiacomi-Lab/biobox/blob/1def01a17682eadc19eb97d07b3e0f5a8700c31f/src/biobox/classes/structure.py#L624

        :param m1_tensor: np.array of shape (N, 3)
        :param m2_tensor: np.array of shape (N, 3)
        :returns: np.array of shape (N,) containing distances
        """
        if m1_tensor.shape != m2_tensor.shape:
            raise ValueError(f"Shape mismatch: {m1_tensor.shape} vs {m2_tensor.shape}")

        # Center
        m1 = m1_tensor - np.mean(m1_tensor, axis=0)
        m2 = m2_tensor - np.mean(m2_tensor, axis=0)

        # Kabsch Algorithm 
        h = np.dot(m2.T, m1)
        V, S, Wt = np.linalg.svd(h)

        reflect = np.sign(np.linalg.det(V) * np.linalg.det(Wt))
        if reflect < 0.0:
            S[-1] = -S[-1]
            V[:, -1] = -V[:, -1]

        # Alignment and Distance
        rotation_matrix = np.dot(V, Wt)
        m2_aligned = np.dot(m2, rotation_matrix)
        
        return np.sqrt(np.sum((m2_aligned - m1)**2, axis=1))

    def get_dope(self, key, refine=True) -> dict[str, np.ndarray]:
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        :param bool refine: if True, refine structures before calculating DOPE score
        :return: dictionary containing DOPE score of dataset, and its decoded counterpart
        """
        dataset = self.get_dataset(key, scale=True)
        decoded = self.get_decoded(key, scale=True)

        dataset_dope = self.get_all_dope_score(dataset, refine=refine)
        decoded_dope = self.get_all_dope_score(decoded, refine=refine)

        return dict(dataset_dope=dataset_dope, decoded_dope=decoded_dope)

    def get_ramachandran(self, key) -> dict[str, np.ndarray]:
        """
        :param str key: key pointing to a dataset previously loaded with :func:`set_dataset <molearn.analysis.MolearnAnalysis.set_dataset>`
        """

        dataset = self.get_dataset(key)
        decoded = self.get_decoded(key)
        ramachandran = {
            f"dataset_{key}": value
            for key, value in self.get_all_ramachandran_score(dataset).items()
        }
        ramachandran.update(
            {
                f"decoded_{key}": value
                for key, value in self.get_all_ramachandran_score(decoded).items()
            }
        )
        return ramachandran

    def get_geometry(self, key) -> dict[str, dict[str, float]]:
        """Clash score, chain breaks and non-planar peptides for a dataset.

        :param str key: key pointing to a dataset or a latent grid
        :return: dictionary with a ``dataset`` entry when ``key`` names a dataset, and
            always a ``decoded`` entry
        """
        from ..scoring.geometry_score import geometry_summary

        out = {}
        if key in self._datasets:
            out["dataset"] = geometry_summary(
                self.get_dataset(key, scale=True), self.indices)
        out["decoded"] = geometry_summary(
            self.get_decoded(key, scale=True), self.indices)
        return out

    def get_refinement(self, key, indices=None, faspr=None, **kwargs) -> list[dict]:
        """Pack side chains and minimise the decoded structures of a dataset.

        :param str key: key pointing to a dataset or a latent grid
        :param indices: optional subset of structure indices; packing and minimisation
            cost seconds per structure, so a whole grid is rarely worth scoring
        :param faspr: FASPR executable; falls back to ``$FASPR_BIN`` then ``PATH``
        :return: one record per structure with ``packable`` and ``minimisable``
        """
        from ..refinement import refine

        decoded = self.get_decoded(key, scale=True).numpy()
        if indices is not None:
            decoded = decoded[np.asarray(indices)]
        return refine(decoded, self.mol, faspr=faspr, **kwargs)

    def scan_geometry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate backbone geometry quality for each decoded grid structure.

        Stores ``Clash_score``, ``Chain_breaks`` and ``Non_planar_peptides`` in
        :attr:`surfaces`.

        :return: ``(clash_surface, xvals, yvals)``
        :raises ValueError: if the latent grid has not been initialised
        """
        from ..scoring.geometry_score import (chain_breaks, clash_score,
                                              non_planar_peptides)

        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before scanning geometry")
        if "Clash_score" not in self.surfaces:
            decoded = self.get_decoded("grid", scale=True)
            metrics = {"Clash_score": [], "Chain_breaks": [], "Non_planar_peptides": []}
            for frame in decoded:
                f = frame.unsqueeze(0)
                metrics["Clash_score"].append(
                    clash_score(f, self.indices)["clashscore"])
                metrics["Chain_breaks"].append(
                    chain_breaks(f, self.indices)["frac_broken"])
                metrics["Non_planar_peptides"].append(
                    non_planar_peptides(f, self.indices)["frac_nonplanar"])
            for name, values in metrics.items():
                self.surfaces[name] = np.array(values).reshape(
                    self.n_samples, self.n_samples)

        return self.surfaces["Clash_score"], self.xvals, self.yvals

    def scan_refinement(self, indices=None, faspr=None, **kwargs):
        """Pack and minimise grid structures, storing pass/fail and energy surfaces.

        Stores ``Packable``, ``Minimisable``, ``Energy_after``, ``Bond_outliers`` and
        ``Angle_outliers`` in :attr:`surfaces`. Points not covered by ``indices`` are
        ``NaN``.

        :param indices: subset of grid indices to refine; all of them if omitted
        :return: ``(minimisable_surface, xvals, yvals)``
        :raises ValueError: if the latent grid has not been initialised
        """
        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before scanning refinement")
        n = self.n_samples ** 2
        idx = np.arange(n) if indices is None else np.asarray(indices)
        records = self.get_refinement("grid", indices=idx, faspr=faspr, **kwargs)

        fields = {"Packable": "packable", "Minimisable": "minimisable",
                  "Energy_after": "e_after", "Bond_outliers": "bond_frac_over_5kT",
                  "Angle_outliers": "angle_frac_over_5kT"}
        for name, field in fields.items():
            flat = np.full(n, np.nan)
            for pos, rec in zip(idx, records):
                value = rec.get(field)
                if value is not None:
                    flat[pos] = float(value)
            self.surfaces[name] = flat.reshape(self.n_samples, self.n_samples)

        return self.surfaces["Minimisable"], self.xvals, self.yvals

    def get_inversions(self, key) -> dict[str, np.ndarray]:
        """
        Get the chirality of Cα atoms in a dataset and its decoded counterpart.
        """

        required_atoms = {"CA", "C", "N", "CB"}
        if not required_atoms.issubset(set(self.atoms)):
            missing = ", ".join(sorted(required_atoms.difference(self.atoms)))
            raise ValueError(
                "Atom selection should include CA, C, N, and CB (missing: %s)"
                % missing
            )

        has_cb = self.indices["CB"] >= 0          # False for glycine
        idx = np.stack([self.indices["N"][has_cb], self.indices["CA"][has_cb],
                        self.indices["C"][has_cb], self.indices["CB"][has_cb]], axis=1)

        if key in self._datasets.keys():
            dataset = self.get_dataset(key, scale=True)
            decoded = self.get_decoded(key, scale=True)
            results_dataset = []
            results_decode = []
            for j in dataset:
                s = (j.view(1, -1, 3)).numpy().squeeze()
                chir_test = self._ca_chirality(
                    s[idx[:, 0], :],
                    s[idx[:, 1], :],
                    s[idx[:, 2], :],
                    s[idx[:, 3], :],
                )
                wrong_chir = chir_test < 0
                results_dataset.append(wrong_chir.sum())
            for j in decoded:
                s = (j.view(1, -1, 3)).numpy().squeeze()
                chir_test = self._ca_chirality(
                    s[idx[:, 0], :],
                    s[idx[:, 1], :],
                    s[idx[:, 2], :],
                    s[idx[:, 3], :],
                )
                wrong_chir = chir_test < 0
                results_decode.append(wrong_chir.sum())
            return dict(dataset_inversions=np.asarray(results_dataset),
                        decoded_inversions=np.asarray(results_decode))

        elif key in self._encoded.keys():
            decoded = self.get_decoded(key, scale=True)
            results_decode = []
            for j in decoded:
                s = (j.view(1, -1, 3)).numpy().squeeze()
                chir_test = self._ca_chirality(
                    s[idx[:, 0], :],
                    s[idx[:, 1], :],
                    s[idx[:, 2], :],
                    s[idx[:, 3], :],
                )
                wrong_chir = chir_test < 0
                results_decode.append(wrong_chir.sum())
            return dict(decoded_inversions=np.asarray(results_decode))


    def get_bondlengths(self, key) -> dict[str, dict[str, np.ndarray]]:
        """
        Get backbone bond lengths of a dataset and its decoded counterpart.
        """
        # Get the atomic indices to calculate different types of bond lengths
        if set(["CA", "C", "N", "CB"]).issubset(set(self.atoms)):
            indices = {"N-CA": [], "CA-C": [], "C-N": [], "CA-CB": []}
        elif set(["CA", "C", "N"]).issubset(set(self.atoms)):
            indices = {"N-CA": [], "CA-C": [], "C-N": []}
        else:
            raise ValueError("Selected atoms should contain at least N, CA, and C.")

        N, CA, C = self.indices["N"], self.indices["CA"], self.indices["C"]
        indices["N-CA"] = list(zip(N, CA))
        indices["CA-C"] = list(zip(CA, C))
        # NOTE: consecutive residues are bonded regardless of chain, so a C-N
        # "bond" is reported across chain breaks. 
        indices["C-N"] = list(zip(C[:-1], N[1:]))
        if "CA-CB" in indices:
            has_cb = self.indices["CB"] >= 0
            indices["CA-CB"] = list(zip(CA[has_cb], self.indices["CB"][has_cb]))

        # Look for the key in self._datasets and self._encoded
        if key in self._datasets.keys():
            dataset = self.get_dataset(key, scale=True)
            decoded = self.get_decoded(key, scale=True)
            dataset_bondlen = {
                k: MolearnAnalysis._bond_lengths(dataset, v) for k, v in indices.items()
            }
            decoded_bondlen = {
                k: MolearnAnalysis._bond_lengths(decoded, v) for k, v in indices.items()
            }
            return dict(
                dataset_bondlen=dataset_bondlen, decoded_bondlen=decoded_bondlen
            )
        elif key in self._encoded.keys():
            decoded = self.get_decoded(key, scale=True)
            decoded_bondlen = {
                k: MolearnAnalysis._bond_lengths(decoded, v) for k, v in indices.items()
            }
            return dict(decoded_bondlen=decoded_bondlen)
        else:
            raise ValueError(
                f"Key {key} not found in _datasets or _encoded. Please load the dataset or setup a grid first."
            )
        
    def get_dihedrals(self, key) -> dict[str, dict[str, np.ndarray]]:
        if key in self._datasets.keys():
            dataset = self.get_dataset(key, scale=True)
            decoded = self.get_decoded(key, scale=True)
            dataset_dihedrals = self._get_dihedrals(dataset)
            decoded_dihedrals = self._get_dihedrals(decoded)
            return dict(dataset_dihedrals=dataset_dihedrals, decoded_dihedrals=decoded_dihedrals)
        elif key in self._encoded.keys():
            decoded = self.get_decoded(key, scale=True)
            decoded_dihedrals = self._get_dihedrals(decoded)
            return dict(decoded_dihedrals=decoded_dihedrals)
        else:
            raise ValueError(
                f"Key {key} not found in _datasets or _encoded. Please load the dataset or setup a grid first."
            )

    def _get_dihedrals(self, data):
        N = data[:, self.indices['N'], :].numpy()
        CA = data[:, self.indices['CA'], :].numpy()
        C = data[:, self.indices['C'], :].numpy()
        C_prev = np.roll(C, shift=1, axis=1)
        N_next = np.roll(N, shift=-1, axis=1)
        CA_next = np.roll(CA, shift=-1, axis=1)

        # φ: C_{i-1}, N_i, CA_i, C_i
        phi = self._dihedrals(C_prev[:, 1:], N[:, 1:], CA[:, 1:], C[:, 1:])
        # ψ: N_i, CA_i, C_i, N_{i+1}
        psi = self._dihedrals(N[:, :-1], CA[:, :-1], C[:, :-1], N_next[:, :-1])
        # ω: CA_i, C_i, N_{i+1}, CA_{i+1}
        omega = self._dihedrals(CA[:, :-1], C[:, :-1], N_next[:, :-1], CA_next[:, :-1])
        dihedrals = {"Phi": phi, "Psi": psi, "Omega": omega}

        if 'CB' in self.atoms:
            valid = (self.indices['CB'] >= 0)   # 0 is a valid atom index
            CB_atoms = self.indices['CB'][valid]
            CB = data[:, CB_atoms, :].numpy()
            N_v  = N[:,  valid, :]
            CA_v = CA[:, valid, :]
            C_v  = C[:,  valid, :]
            imp = self._dihedrals(N_v, CA_v, C_v, CB)
            dihedrals['Improper Torsion'] = imp

        return dihedrals
    
    def get_angles(self, key) -> dict[str, dict[str, np.ndarray]]:
        if key in self._datasets.keys():
            dataset = self.get_dataset(key, scale=True)
            decoded = self.get_decoded(key, scale=True)
            dataset_angles = self._get_angles(dataset)
            decoded_angles = self._get_angles(decoded)
            return dict(dataset_angles=dataset_angles, decoded_angles=decoded_angles)
        elif key in self._encoded.keys():
            decoded = self.get_decoded(key, scale=True)
            decoded_angles = self._get_angles(decoded)
            return dict(decoded_angles=decoded_angles)
        else:
            raise ValueError(
                f"Key {key} not found in _datasets or _encoded. Please load the dataset or setup a grid first."
            )

    def _get_angles(self, data):
        N = data[:, self.indices['N'], :].numpy()
        CA = data[:, self.indices['CA'], :].numpy()
        C = data[:, self.indices['C'], :].numpy()
        O = data[:, self.indices['O'], :].numpy()
        N_next = np.roll(N, shift=-1, axis=1)
        CA_next = np.roll(CA, shift=-1, axis=1)

        N_CA_C = self._angles(N, CA, C)
        CA_C_N_next = self._angles(CA[:, :-1], C[:, :-1], N_next[:, :-1])
        C_N_next_CA_next = self._angles(C[:, :-1], N_next[:, :-1], CA_next[:, :-1])
        CA_C_O = self._angles(CA, C, O)
        O_C_N_next = self._angles(O[:, :-1], C[:, :-1], N_next[:, :-1])
        angles = {
            "N-CA-C": N_CA_C,
            "CA-C-N": CA_C_N_next,
            "C-N-CA": C_N_next_CA_next,
            "CA-C-O": CA_C_O,
            "O-C-N": O_C_N_next,
        }
        if 'CB' in self.atoms:
            valid = (self.indices['CB'] >= 0)   # 0 is a valid atom index
            CB_atoms = self.indices['CB'][valid]
            CB = data[:, CB_atoms, :].numpy()
            N_v  = N[:,  valid, :]
            CA_v = CA[:, valid, :]
            C_v  = C[:,  valid, :]
            N_CA_CB = self._angles(N_v, CA_v, CB)
            CA_CB_C = self._angles(CA_v, CB, C_v)
            angles['N-CA-CB'] = N_CA_CB
            angles['CA-CB-C'] = CA_CB_C
        return angles

    def setup_grid(self, samples=64, bounds_from=None, bounds=None, padding=0.1) -> str:
        """
        Define a NxN point grid regularly sampling the latent space.

        :param int samples: grid size (build a samples x samples grid)
        :param str/list bounds_from: Name(s) of datasets to use as reference, either as single string, a list of strings, or 'all'
        :param tuple/list bounds: tuple (xmin, xmax, ymin, ymax) or None
        :param float padding: define size of extra spacing around boundary conditions (as ratio of axis dimensions)

        Structures, surfaces and step lengths calculated on a previous grid are discarded.
        """

        key = "grid"
        self._clear_grid_results()

        if bounds is None:
            if bounds_from is None:
                bounds_from = "all"

            bounds = self._get_bounds(bounds_from)

        bx = (bounds[1] - bounds[0]) * padding
        by = (bounds[3] - bounds[2]) * padding
        self.xvals = np.linspace(bounds[0] - bx, bounds[1] + bx, samples)
        self.yvals = np.linspace(bounds[2] - by, bounds[3] + by, samples)
        self.n_samples = samples
        meshgrid = np.meshgrid(self.xvals, self.yvals)
        stack = np.stack(meshgrid, axis=2).reshape(-1, 1, 2)
        self.set_encoded(key, stack)

        return key

    def _clear_grid_results(self):
        """
        Discard everything calculated on the current grid: the structures decoded
        from it, the dataset :func:`scan_error` builds from them, all surfaces, and
        the step lengths of :func:`scan_pullback_lengths`.
        """
        for grid_key in ("grid", "grid_decoded"):
            if grid_key in self._encoded:
                del self._encoded[grid_key]
            if grid_key in self._decoded:
                del self._decoded[grid_key]
            if grid_key in self._datasets:
                del self._datasets[grid_key]

        self.surfaces.clear()

        if hasattr(self, "step_lengths"):
            del self.step_lengths

    def _get_bounds(self, bounds_from, exclude=["grid", "grid_decoded"]):
        """
        :param bounds_from: keys of datasets to be considered for identification of boundaries in latent space
        :param exclude: keys of dataset not to consider
        :return: four scalars as edges of x and y axis: xmin, xmax, ymin, ymax
        """
        if isinstance(exclude, str):
            exclude = [
                exclude,
            ]

        if bounds_from == "all":
            bounds_from = [key for key in self._datasets.keys() if key not in exclude]
        elif isinstance(bounds_from, str):
            bounds_from = [
                bounds_from,
            ]

        xmin, ymin, xmax, ymax = [], [], [], []
        for key in bounds_from:
            z = self.get_encoded(key)
            xmin.append(z[:, 0].min())
            ymin.append(z[:, 1].min())
            xmax.append(z[:, 0].max())
            ymax.append(z[:, 1].max())

        xmin, ymin = min(xmin), min(ymin)
        xmax, ymax = max(xmax), max(ymax)
        return xmin, xmax, ymin, ymax

    def scan_error_from_target(self, key, index=None, align=True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute an RMSD surface against a specific target structure.

        A dataset must already be registered under ``key`` and a latent space grid
        generated via :meth:`setup_grid`. The method decodes the grid, compares each
        structure against the selected target, and caches the resulting surface in
        :attr:`surfaces` under an autogenerated key.

        :param key: Dataset label previously registered with :meth:`set_dataset`.
        :param index: Optional index selecting a single structure from a dataset
            containing multiple conformations. If omitted, the dataset is expected
            to contain exactly one frame.
        :param align: Whether to superimpose decoded structures onto the target
            prior to RMSD evaluation.
        :returns: Tuple ``(surface, xvals, yvals)`` where ``surface`` is a
            ``(samples, samples)`` NumPy array containing RMSD values and
            ``xvals``/``yvals`` are the latent grid axes.
        :raises ValueError: If the latent grid has not been initialised or the
            target dataset does not contain exactly one conformation.
        """
        s_key = (
            f"RMSD_from_{key}" if index is None else f"RMSD_from_{key}_index_{index}"
        )
        if s_key not in self.surfaces:
            if "grid" not in self._encoded:
                raise ValueError("Call MolearnAnalysis.setup_grid before scanning errors")
            target = (
                self.get_dataset(key, scale=True)
                if index is None
                else self.get_dataset(key, scale=True)[index].unsqueeze(0)
            )
            if target.shape[0] != 1:
                msg = f"dataset {key} shape is {target.shape}. \
                A dataset with a single conformation is expected.\
                Either pass a key that points to a single structure or pass the index of the \
                structure you want, e.g., analyser.scan_error_from_target(key, index=0)"
                raise Exception(msg)

            # target and decoded structures are both in Angstrom
            decoded = self.get_decoded("grid", scale=True)
            if align:
                crd_ref = as_numpy(target)
                crd_mdl = as_numpy(decoded)
                m = deepcopy(self.mol)
                m.coordinates = np.concatenate([crd_ref, crd_mdl])
                m.set_current(0)
                rmsd = np.array([m.rmsd(0, i) for i in range(1, len(m.coordinates))])
            else:
                # arrays are [structures, atoms, 3]
                squared_dist = ((decoded - target) ** 2).sum(axis=2)
                rmsd = squared_dist.mean(axis=1).sqrt()
            self.surfaces[s_key] = as_numpy(
                rmsd.reshape(self.n_samples, self.n_samples)
            )

        return self.surfaces[s_key], self.xvals, self.yvals

    def scan_error(self, s_key="Network_RMSD", z_key="Network_z_drift") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate autoencoder consistency over the latent grid.

        The method decodes the latent grid, re-encodes the resulting structures and
        performs a second decode to estimate reconstruction drift. Two surfaces are
        produced: RMSD between first- and second-pass decodes, and the latent space
        drift between original and re-encoded grid coordinates. Results are cached
        in :attr:`surfaces` using the provided keys.

        :param s_key: Cache key for the RMSD surface (overwritten internally to the
            default value in order to maintain backwards compatibility).
        :param z_key: Cache key for the latent drift surface (also overwritten to
            the default value).
        :returns: Tuple ``(rmsd_surface, z_surface, xvals, yvals)`` where each
            surface is shaped ``(samples, samples)``.
        :raises ValueError: If a latent grid has not been initialised via
            :meth:`setup_grid`.
        """
        s_key = "Network_RMSD"
        z_key = "Network_z_drift"
        if s_key not in self.surfaces:
            if "grid" not in self._encoded:
                raise ValueError("Call MolearnAnalysis.setup_grid before scanning errors")
            decoded = self.get_decoded("grid")  # decode grid
            std = getattr(self, "stdval")
            mean = getattr(self, "meanval")
            bundle = DatasetBundle(
                dataset=decoded,
                std=std,
                mean=mean,
                standardise=getattr(self, "standardise", True),
            )
            self._ensure_dataset_shape("grid_decoded", bundle)
            self._datasets["grid_decoded"] = bundle
            # encode, and decode a second time
            decoded_2 = self.get_decoded("grid_decoded")
            grid = self.get_encoded("grid")  # retrieve original grid
            grid_2 = self.get_encoded("grid_decoded")  # retrieve decoded encoded grid

            # RMSD in Angstrom, arrays are [structures, atoms, 3]
            difference = (decoded - decoded_2) * self.stdval
            squared_dist = (difference ** 2).sum(axis=2)
            rmsd = squared_dist.mean(axis=1).sqrt()

            # one row of latent coordinates per grid point, for both arrays
            n_points = grid.shape[0]
            grid = grid.reshape(n_points, -1)
            grid_2 = grid_2.reshape(n_points, -1)
            if grid.shape != grid_2.shape:
                raise ValueError(
                    f"grid has shape {tuple(grid.shape)}, its re-encoding has shape {tuple(grid_2.shape)}"
                )
            # root mean square difference over the latent coordinates of each point
            z_drift = ((grid - grid_2) ** 2).mean(axis=1).sqrt()

            self.surfaces[s_key] = rmsd.reshape(self.n_samples, self.n_samples).numpy()
            self.surfaces[z_key] = z_drift.reshape(
                self.n_samples, self.n_samples
            ).numpy()

        return self.surfaces[s_key], self.surfaces[z_key], self.xvals, self.yvals

    def _ramachandran_score(self, frame):
        """
        returns multiprocessing AsyncResult
        AsyncResult.get() will return the result
        """
        if not hasattr(self, "ramachandran_score_class"):
            self.ramachandran_score_class = Parallel_Ramachandran_Score(
                self.mol, self.processes
            )
        if len(frame.shape) != 2:
            raise ValueError(
                f"Expected 2D data for Ramachandran score, received {len(frame.shape)}D"
            )
        if frame.shape[0] == 3:
            f = frame.permute(1, 0)
        elif frame.shape[1] == 3:
            f = frame
        else:
            raise ValueError(
                "Ramachandran score expects coordinate arrays with dimension 3 along either axis 0 or axis 1"
            )
        if isinstance(f, torch.Tensor):
            f = f.data.cpu().numpy()

        return self.ramachandran_score_class.get_score(f)

    def _dope_score(self, frame, refine=True):
        """
        returns multiprocessing AsyncResult
        AsyncResult.get() will return the result
        """
        if not hasattr(self, "dope_score_class"):
            self.dope_score_class = Parallel_DOPE_Score(self.mol, self.processes)

        if len(frame.shape) != 2:
            raise ValueError(
                f"Expected 2D data for DOPE score, received {len(frame.shape)}D"
            )
        if frame.shape[0] == 3:
            f = frame.permute(1, 0)
        elif frame.shape[1] == 3:
            f = frame
        else:
            raise ValueError(
                "DOPE score expects coordinate arrays with dimension 3 along either axis 0 or axis 1"
            )
        if isinstance(f, torch.Tensor):
            f = f.data.cpu().numpy()

        return self.dope_score_class.get_score(f, refine=refine)
    
    @staticmethod
    def _angles(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """
        Calculate the angle between three points in 3D space using NumPy.
        
        :param np.ndarray p0: Cartesian coordinates of the first point (shape: (..., 3))
        :param np.ndarray p1: Cartesian coordinates of the second point (shape: (..., 3))
        :param np.ndarray p2: Cartesian coordinates of the third point (shape: (..., 3))
        :return: Bond angle in radians (shape: (...,))
        """
        b0 = p0 - p1
        b1 = p2 - p1
        b0_norm = b0 / np.linalg.norm(b0, axis=-1, keepdims=True)
        b1_norm = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
        dot_product = np.einsum('...i,...i->...', b0_norm, b1_norm)
        return np.arccos(dot_product)

    @staticmethod
    def _dihedrals(p0, p1, p2, p3):
        """
        Calculate the dihedral angle between four points in 3D space.

        :param numpy.array p0: Cartesian coordinates of first point
        :param numpy.array p1: Cartesian coordinates of second point
        :param numpy.array p2: Cartesian coordinates of third point
        :param numpy.array p3: Cartesian coordinates of fourth point
        :return: dihedral angle in radians
        """
        b0 = p0 - p1
        b1 = p2 - p1
        b2 = p3 - p2
        b1 /= np.linalg.norm(b1, axis=-1, keepdims=True)
        v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
        w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
        v /= np.linalg.norm(v, axis=-1, keepdims=True)
        w /= np.linalg.norm(w, axis=-1, keepdims=True)
        x = np.sum(v * w, axis=-1)
        y = np.sum(np.cross(b1, v) * w, axis=-1)
        return np.arctan2(y, x)
    
    @staticmethod
    def _ca_chirality(n, ca, c, cb):
        """
        Compute the chirality of Cα atoms given vectors of coordinates of N, Cα, C, and Cβ atoms.

        :param numpy.array n: Cartesian coordinates of N atom
        :param numpy.array ca: Cartesian coordinates of CA atom
        :param numpy.array c: Cartesian coordinates of C atom
        :param numpy.array cb: Cartesian coordinates of CB atom
        """
        ca_n = n - ca
        ca_c = c - ca
        cb_ca = cb - ca
        normal = np.cross(ca_n, ca_c)
        dot = np.einsum("ij,ij->i", normal, cb_ca)

        return dot

    @staticmethod
    def _bond_lengths(crds, indices):
        """
        Calculate bond lengths between pairs of atoms.

        :param numpy.array crds: Cartesian coordinates of all atoms
        :param list indices: list of tuples containing pairs of atom indices

        :return numpy.array: bond lengths
        """
        bond_lengths = [
        np.linalg.norm(crds[:, i[0], :] - crds[:, i[1], :], axis=1) for i in indices
        ]
        return np.array(bond_lengths)

    def get_all_ramachandran_score(self, tensor) -> dict[str, np.ndarray]:
        """
        Calculate Ramachandran score of an ensemble of atomic conrdinates.

        :param tensor: `torch.Tensor` or `numpy.ndarray` with shape [B, N, 3] containing Cartesian coordinates of atoms.
        :return: dictionary with keys 'favored', 'allowed', 'outliers', and 'total' containing arrays of Ramachandran scores
        """
        rama = dict(favored=[], allowed=[], outliers=[], total=[])
        results = []
        for f in tensor:
            results.append(self._ramachandran_score(f))
        for r in tqdm(results, desc="Calc rama"):
            favored, allowed, outliers, total = r.get()
            rama["favored"].append(favored)
            rama["allowed"].append(allowed)
            rama["outliers"].append(outliers)
            rama["total"].append(total)
        return {key: np.array(value) for key, value in rama.items()}

    def get_all_dope_score(self, tensor, refine=True) -> np.ndarray:
        """
        Calculate DOPE score of an ensemble of atom coordinates.

        :param tensor: `torch.Tensor` or `numpy.ndarray` with shape [B, N, 3] containing Cartesian coordinates of atoms.
        :param bool refine: if True, return DOPE score of input and output structure after refinement
        """
        results = []
        for f in tensor:
            results.append(self._dope_score(f, refine=refine))
        results = np.array([r.get() for r in tqdm(results, desc="Calc Dope")])
        return results

    def reference_dope_score(self, frame) -> float:
        """
        :param numpy.array frame: array with shape [1, N, 3] with Cartesian coordinates of atoms
        :return: DOPE score
        """
        self.mol.coordinates = deepcopy(frame)
        self.mol.write_pdb("tmp.pdb", split_struc=False)
        env = Environ()
        env.libs.topology.read(file="$(LIB)/top_heav.lib")
        env.libs.parameters.read(file="$(LIB)/par.lib")
        mdl = complete_pdb(env, "tmp.pdb")
        atmsel = Selection(mdl)
        score = atmsel.assess_dope()
        return score

    def scan_dope(self, key=None, refine=True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score decoded structures with DOPE over the latent grid.

        Each point on the latent grid is decoded, optionally refined, and assessed
        using the DOPE potential. The resulting surface is cached under ``key`` for
        reuse. When ``refine == "both"`` each structure is scored before and after
        refinement, and the two surfaces are cached separately.

        :param key: Optional cache key. When omitted, ``'DOPE_refined'`` or
            ``'DOPE_unrefined'`` is used according to the ``refine`` option. When
            ``refine`` is ``"both"``, the two surfaces are cached under ``'DOPE_unrefined'``
            and ``'DOPE_refined'``, or under ``key + '_unrefined'`` and ``key + '_refined'``
            if a key is given.
        :param refine: If ``True`` (default) the decoded coordinates are minimised
            prior to scoring. When set to ``"both"`` raw and refined scores are
            computed.
        :returns: Tuple ``(surface, xvals, yvals)`` where ``surface`` is of shape
            ``(samples, samples)``, or ``(samples, samples, 2)`` when ``refine`` is
            ``"both"``, holding the unrefined scores followed by the refined ones.
        :raises ValueError: If the latent grid has not been initialised.
        """

        if refine == "both":
            if key is None:
                unrefined_key = "DOPE_unrefined"
                refined_key = "DOPE_refined"
            else:
                unrefined_key = f"{key}_unrefined"
                refined_key = f"{key}_refined"

            if unrefined_key not in self.surfaces or refined_key not in self.surfaces:
                if "grid" not in self._encoded:
                    raise ValueError("Call MolearnAnalysis.setup_grid before scanning DOPE scores")
                decoded = self.get_decoded("grid") * self.stdval
                result = self.get_all_dope_score(decoded, refine="both")
                both = as_numpy(result.reshape(self.n_samples, self.n_samples, 2))
                self.surfaces[unrefined_key] = both[:, :, 0]
                self.surfaces[refined_key] = both[:, :, 1]

            surface = np.stack([self.surfaces[unrefined_key], self.surfaces[refined_key]], axis=2)
            return surface, self.xvals, self.yvals

        if key is None:
            if refine:
                key = "DOPE_refined"
            else:
                key = "DOPE_unrefined"

        if key not in self.surfaces:
            if "grid" not in self._encoded:
                raise ValueError("Call MolearnAnalysis.setup_grid before scanning DOPE scores")
            decoded = self.get_decoded("grid") * self.stdval
            result = self.get_all_dope_score(decoded, refine=refine)
            self.surfaces[key] = as_numpy(
                result.reshape(self.n_samples, self.n_samples)
            )

        return self.surfaces[key], self.xvals, self.yvals

    def scan_ramachandran(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate Ramachandran statistics for each decoded grid structure.

        The method decodes the latent grid, executes Ramachandran scoring for every
        structure, and stores four resulting surfaces (favoured/allowed/outliers/
        total) in :attr:`surfaces` with keys prefixed by ``"Ramachandran_"``.

        :returns: Tuple ``(favoured_surface, xvals, yvals)`` with the preferred
            surface for convenience. The remaining surfaces can be retrieved from
            :attr:`surfaces` using their respective keys.
        :raises ValueError: If the latent grid has not been initialised.
        """
        keys = {
            i: f"Ramachandran_{i}" for i in ("favored", "allowed", "outliers", "total")
        }
        if list(keys.values())[0] not in self.surfaces:
            if "grid" not in self._encoded:
                raise ValueError("Call MolearnAnalysis.setup_grid before scanning Ramachandran")
            decoded = self.get_decoded("grid")
            rama = self.get_all_ramachandran_score(decoded)
            for key, value in rama.items():
                self.surfaces[keys[key]] = value.reshape(self.n_samples, self.n_samples)

        return self.surfaces["Ramachandran_favored"], self.xvals, self.yvals

    def scan_ca_chirality(self):
        """Populate a surface describing Cα chirality inversions.

        Decodes the latent grid and counts the number of chirality inversions per
        structure (i.e. negative triple products for Cα neighbourhoods). The
        resulting surface is cached under the ``"Chirality"`` key within
        :attr:`surfaces`.

        :raises ValueError: If the latent grid has not been initialised prior to
            invocation.
        """

        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before scanning chirality")
        inversions = self.get_inversions("grid")['decoded_inversions']
        self.surfaces["Chirality"] = np.array(inversions).reshape(
            self.n_samples, self.n_samples
        )

    def scan_bondlength(self):
        """Derive bond-length statistics across the latent grid.

        Each grid structure is analysed for backbone bond lengths, and the mean and
        standard deviation for every bond type are cached in :attr:`surfaces` using
        descriptive keys (e.g. ``"N-CA"`` and ``"N-CA_std"``).

        :raises ValueError: If the latent grid has not been initialised.
        """

        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before scanning bond lengths")
        bond_lengths_dict = self.get_bondlengths(key='grid')
        for k, v in bond_lengths_dict['decoded_bondlen'].items():
            self.surfaces[k] = v.mean(axis=0).reshape(self.n_samples, self.n_samples)
            self.surfaces[k+'_std'] = v.std(axis=0).reshape(self.n_samples, self.n_samples)

    def scan_pullback_lengths(self, key="Pullback_speed", progress=None):
        """Evaluate the structural change between neighbouring points of the latent grid.

        The length of the step between two neighbouring grid points is the
        dRMSD (in Angstrom) between the structures decoded at them, see
        :func:`pullback_step_lengths <molearn.analysis.path.pullback_step_lengths>`.
        The structures decoded on the grid are reused if another scan has
        produced them already (see :func:`get_decoded`).
        The lengths are kept in :attr:`step_lengths`, in the format
        :func:`get_path <molearn.analysis.path.get_path>` expects. The mean
        ratio between the length of the steps leaving a grid point and the
        latent space distance they cover (Angstrom per latent space unit) is
        stored under ``key`` within :attr:`surfaces`.

        :param key: Cache key for the resulting surface.
        :param progress: If None (default), a progress bar is printed. Otherwise,
            callable called as ``progress(done, total)`` while the lengths are
            calculated.
        :returns: Tuple ``(step_lengths, xvals, yvals)`` with ``step_lengths``
            shaped ``(samples, samples, 4)`` and indexed as ``step_lengths[x, y]``
            (unlike the surfaces, indexed as ``[y, x]``).
        :raises ValueError: If the latent grid has not been initialised.
        """
        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before scanning pull-back lengths")

        expected_shape = (self.n_samples, self.n_samples, 4)
        if key not in self.surfaces or not hasattr(self, "step_lengths") or self.step_lengths.shape != expected_shape:
            # decoded structures are stored one row of the grid (fixed y) after the other
            decoded = self.get_decoded("grid")
            n = self.n_samples
            grid = decoded.reshape(n, n, decoded.shape[1], decoded.shape[2]).transpose(0, 1)

            if progress is None:
                bar = tqdm(total=n, desc="Calc pull-back lengths")

                def report(done, total):
                    bar.update(done - bar.n)
            else:
                bar = None
                report = progress

            try:
                self.step_lengths = structure_step_lengths(grid, stdval=float(self.stdval),
                                                           batch_size=self.batch_size, progress=report)
            finally:
                if bar is not None:
                    bar.close()

            # latent space distance covered by each of the four steps stored per grid point
            dx = abs(self.xvals[1] - self.xvals[0])
            dy = abs(self.yvals[1] - self.yvals[0])
            covered = np.array([dx, dy, np.hypot(dx, dy), np.hypot(dx, dy)])
            speed = self.step_lengths / covered

            # the last grid point has no step stored: it takes the value of its neighbour
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                surface = np.nanmean(speed, axis=2)

            surface[-1, -1] = surface[-2, -1]
            self.surfaces[key] = surface.T

        return self.step_lengths, self.xvals, self.yvals

    def scan_custom(self, fct, params, key):
        """Evaluate a user-defined metric over the latent grid.

        Decodes the latent grid, applies ``fct`` to each structure, and stores the
        resulting surface under ``key`` within :attr:`surfaces`.

        :param fct: Callable accepting coordinates shaped ``(1, N, 3)`` (after
            rescaling) and returning a scalar.
        :param params: Iterable of additional parameters forwarded to ``fct``.
        :param key: Cache key for the resulting surface.
        :returns: Tuple ``(surface, xvals, yvals)`` with ``surface`` shaped
            ``(samples, samples)``.
        :raises ValueError: If the latent grid has not been initialised.
        """
        if "grid" not in self._encoded:
            raise ValueError("Call MolearnAnalysis.setup_grid before running custom scans")
        decoded = self.get_decoded("grid", scale=True)
        results = []
        for i, j in enumerate(decoded):
            s = j.unsqueeze(0).numpy()
            results.append(fct(s, *params))
        self.surfaces[key] = np.array(results).reshape(self.n_samples, self.n_samples)

        return self.surfaces[key], self.xvals, self.yvals

    def _pdb_file(
        self,
        prot_coords: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pdb_file: str,
    ) -> None:
        """
        Create pdb file for given coordinates

        :param np.ndarray[tuple[int, int], np.dtype[np.float64]] prot_coords: coordinates of all atoms of a protein
        :param str pdb_file: path where the pdb file should be stored
        """
        pdb_data = self.mol.data
        with open(
            pdb_file,
            "w+",
        ) as cfile:
            for ck, k in enumerate(prot_coords):
                cfile.write(
                    # The charge output is incorrect. It's optional in pdb so I leave it blank.
                    # f"{str(pdb_data['atom'][ck]):6s}{int(pdb_data['index'][ck]):5d} {str(pdb_data['name'][ck]):^4s}{'':1s}{str(pdb_data['resname'][ck]):3s} {str(pdb_data['chain'][ck]):1s}{int(pdb_data['resid'][ck]):4d}{'':1s}   {k[0]:8.3f}{k[1]:8.3f}{k[2]:8.3f}{float(pdb_data['occupancy'][ck]):6.2f}{float(pdb_data['beta'][ck]):6.2f}          {str(pdb_data['atomtype'][ck]):>2s}{str(pdb_data['charge'][ck]):2s}\n"
                    f"{str(pdb_data['atom'][ck]):6s}{int(pdb_data['index'][ck]):5d} {str(pdb_data['name'][ck]):^4s}{'':1s}{str(pdb_data['resname'][ck]):3s} {str(pdb_data['chain'][ck]):1s}{int(pdb_data['resid'][ck]):4d}{'':1s}   {k[0]:8.3f}{k[1]:8.3f}{k[2]:8.3f}{float(pdb_data['occupancy'][ck]):6.2f}{float(pdb_data['beta'][ck]):6.2f}          {str(pdb_data['atomtype'][ck]):>2s}\n"
                )

    def generate(
        self,
        crd: np.ndarray[tuple[int, int], np.dtype[np.float64]],
        pdb_path: str | None = None,
        pack: bool = False,
        minimise: bool = False,
        faspr: str | None = None,
        **refine_kwargs,
    ) -> np.ndarray[tuple[int, int, int], np.dtype[np.float64]]:
        """
        Generate a collection of protein conformations, given coordinates in the latent space.

        Decoded structures carry only the selected atoms. ``pack`` adds side chains with
        FASPR and ``minimise`` relaxes the result with ff14SB and GBn2 implicit solvent
        (:mod:`molearn.refinement`), writing the refined PDBs to ``pdb_path``.

        :param numpy.array crd: coordinates in the latent space, as a (Nx2) array
        :param str pdb_path: directory for the generated PDBs, named ``s_i.pdb`` where
            ``i`` indexes ``crd``. Required when ``pack`` is True.
        :param bool pack: model side chains onto the generated backbones with FASPR.
        :param bool minimise: energy-minimise the packed structures. Requires ``pack``.
        :param str faspr: FASPR executable; falls back to ``$FASPR_BIN`` then ``PATH``.
        :param refine_kwargs: forwarded to
            :func:`molearn.refinement.minimise.minimise_structures`.

        :return: collection of protein conformations in the Cartesian space (NxMx3, where M is the number of atoms in the protein)
        :raises ValueError: if ``minimise`` is set without ``pack``, or ``pack`` without
            ``pdb_path``.
        """
        if "relax" in refine_kwargs:
            raise TypeError(
                "generate() no longer takes `relax`. Use `pack=True, minimise=True` instead, or call get_refinement() for the per-structure packable/minimisable records."
            )
        if minimise and not pack:
            raise ValueError(
                "minimise=True requires pack=True: the decoded structures carry only "
                "the selected atoms, and minimising them without modelled side chains "
                "relaxes a molecule the force field was not given."
            )
        if pack and pdb_path is None:
            raise ValueError("pack=True requires pdb_path, the directory for the PDBs")
        with torch.no_grad():
            key = list(self._datasets)[0]
            bundle = self._datasets[key]
            # if not on cpu transfer data back to cpu before converting it to numpy array
            if self.device == "cpu":
                z = torch.tensor(crd).float()
                s = (
                    self.network.decode(z)[:, :bundle.dataset.shape[1], : ]
                    .numpy()
                )
            else:
                z = torch.tensor(crd).float().to(self.device)
                s = (
                    self.network.decode(z)[:, :bundle.dataset.shape[1], : ]
                    .cpu()
                    .numpy()
                )
        gen_prot_coords = s * self.stdval + self.meanval

        # create pdb files
        struct_paths = []
        if pdb_path is not None:
            os.makedirs(pdb_path, exist_ok=True)
            for i, coord in enumerate(
                tqdm(gen_prot_coords, desc="Generating pdb files")
            ):
                struct_paths.append(os.path.join(pdb_path, f"s_{i}.pdb"))
                self._pdb_file(coord, struct_paths[-1])

        if pack:
            # One batched call, not one per structure: minimise_structures builds the
            # OpenMM System and Context once and reuses them across the list, and
            # pack_sidechains sizes a process pool to the cores. 
            # FASPR reads the s_i.pdb files just written
            from ..refinement import minimise_structures, pack_sidechains

            packed, packable = pack_sidechains(struct_paths, pdb_path, faspr=faspr)
            n_packed = sum(packable)
            if not minimise:
                print(f"packed {n_packed} of {len(packable)} structures -> {pdb_path}")
            else:
                records = minimise_structures(packed, out_dir=pdb_path, **refine_kwargs)
                n_min = sum(r["minimisable"] for r in records)
                print(f"packed {n_packed} of {len(packable)} structures, minimised "
                      f"{n_min} of them -> {pdb_path}")
                if n_min < len(packable):
                    print("  some structures failed; call get_refinement() for the "
                          "per-structure records")

        return gen_prot_coords

    def __getstate__(self):
        return {
            key: value
            for key, value in dict(self.__dict__).items()
            if key not in ["dope_score_class", "ramachandran_score_class"]
        }

    def _cleanup_ramachandran_score(self):
        """
        Explicitly closes the multiprocessing pool if it was initialised.
        """
        if hasattr(self, "ramachandran_score_class") and self.ramachandran_score_class:
            self.ramachandran_score_class._close()

    def _cleanup_dope_score(self):
        """
        Explicitly closes the multiprocessing pool if it was initialised.
        """
        if hasattr(self, "dope_score_class") and self.dope_score_class:
            self.dope_score_class._close()

    def __del__(self):
        """
        Called when the instance is garbage collected.
        Guarantees cleanup.
        """
        self._cleanup_ramachandran_score()
        self._cleanup_dope_score()

    @property
    def datasets(self) -> dict[str, torch.Tensor]:
        return {key: bundle.dataset for key, bundle in self._datasets.items()}
    
    @property
    def encoded(self) -> dict[str, torch.Tensor]:
        return dict(self._encoded)