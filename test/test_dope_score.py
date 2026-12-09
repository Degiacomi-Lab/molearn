import unittest
import sys
import os
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(sys.path[0]), "src"))
from molearn.data import PDBData

try:
    import modeller  # noqa: F401
    from molearn.scoring.dope_score import DOPE_Score
    has_modeller = True
except Exception:
    has_modeller = False

ATOMS = ["N", "CA", "C", "O", "CB"]


def write_chains(path, chains, shift):
    '''
    Write a PDB file holding one copy of the test protein per chain name, each
    translated by a multiple of shift (in Angstrom) along the x axis.
    '''
    with open("MurD_test_topo.pdb") as f:
        lines = [line for line in f if line.startswith("ATOM")]

    with open(path, "w") as f:
        serial = 1
        for k, chain in enumerate(chains):
            for line in lines:
                x = float(line[30:38]) + k * shift
                f.write(line[:6] + "%5d" % serial + line[11:21] + chain + line[22:30] + "%8.3f" % x + line[38:])
                serial += 1

            f.write("TER\n")

        f.write("END\n")


def load(path):
    '''
    :return: molecule and coordinates (in Angstrom, shape [N, 3]) of the structure in a PDB file
    '''
    data = PDBData(filename=[path], atoms=ATOMS)
    data.prepare_dataset()
    coords = (data.dataset[0] * data.std + data.mean).numpy()
    if coords.shape[0] == 3:
        coords = coords.T

    return data.frame(), coords


@unittest.skipUnless(has_modeller, "modeller is not available")
class Test_DOPE_Score(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cwd = os.getcwd()

        monomer = os.path.join(cls.tmp.name, "monomer.pdb")
        write_chains(monomer, ["A"], 0.0)
        cls.mol_monomer, cls.crd_monomer = load(monomer)

        # two chains far enough from each other not to interact
        dimer = os.path.join(cls.tmp.name, "dimer.pdb")
        write_chains(dimer, ["A", "B"], 500.0)
        cls.mol_dimer, cls.crd_dimer = load(dimer)

        # DOPE_Score writes a temporary file in the current folder
        os.chdir(cls.tmp.name)
        cls.score_monomer = DOPE_Score(cls.mol_monomer)
        cls.score_dimer = DOPE_Score(cls.mol_dimer)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.cwd)
        cls.tmp.cleanup()

    def test_every_atom_is_mapped_once(self):
        n_monomer = len(self.mol_monomer.data)
        self.assertEqual(sorted(self.score_monomer.fast_atom_order), list(range(n_monomer)))
        self.assertEqual(sorted(self.score_dimer.fast_atom_order), list(range(2 * n_monomer)))

    def test_atoms_are_mapped_to_their_own_chain(self):
        chains = self.mol_dimer.data["chain"].values
        for i, atom in enumerate(self.score_dimer.fast_ss):
            self.assertEqual(chains[self.score_dimer.fast_atom_order[i]], atom.residue.chain.name)

    def test_coordinates_reach_modeller(self):
        self.score_dimer.get_dope(self.crd_dimer)
        for i, atom in enumerate(self.score_dimer.fast_ss):
            expected = self.crd_dimer[self.score_dimer.fast_atom_order[i]]
            self.assertTrue(np.allclose([atom.x, atom.y, atom.z], expected, atol=1e-3))

    def test_score_is_finite(self):
        for refine in (False, True):
            score = self.score_monomer.get_dope(self.crd_monomer, refine=refine)
            self.assertTrue(np.isfinite(score))
            self.assertLess(score, 0)

    def test_non_interacting_chains_add_up(self):
        monomer = self.score_monomer.get_dope(self.crd_monomer)
        dimer = self.score_dimer.get_dope(self.crd_dimer)
        self.assertAlmostEqual(dimer / (2 * monomer), 1.0, places=3)

    def test_second_chain_affects_score(self):
        # the score responds to a change in the coordinates of the second chain only
        n_monomer = len(self.mol_monomer.data)
        altered = self.crd_dimer.copy()
        rng = np.random.default_rng(0)
        altered[n_monomer:] += rng.normal(0.0, 1.0, (n_monomer, 3))
        self.assertNotAlmostEqual(self.score_dimer.get_dope(altered), self.score_dimer.get_dope(self.crd_dimer), places=1)

    def test_get_all_dope_matches_get_dope(self):
        both = self.score_dimer.get_all_dope(np.array([self.crd_dimer, self.crd_dimer]))
        self.assertEqual(both.shape, (2,))
        self.assertAlmostEqual(both[0], self.score_dimer.get_dope(self.crd_dimer), places=3)
        self.assertAlmostEqual(both[0], both[1], places=3)

    def test_missing_atom_is_reported(self):
        # an atom name modeller expects, which the molecule calls differently
        mol, crd = load(os.path.join(self.tmp.name, "monomer.pdb"))
        names = mol.data["name"].values.copy()
        index = int(np.where(names == "CB")[0][0])
        names[index] = "XX"
        mol.data["name"] = names
        with self.assertRaises(ValueError):
            DOPE_Score(mol)


if __name__ == "__main__":
    unittest.main()
