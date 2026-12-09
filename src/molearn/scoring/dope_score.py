import numpy as np
from copy import deepcopy

from ..utils import ShutUp, random_string
try:
    import modeller
    from modeller import environ, log, selection
    from modeller.scripts import complete_pdb
    from modeller.optimizers import ConjugateGradients
except Exception as e:
    print('Error importing modeller: ')
    print(e)

from multiprocessing import get_context
import os
    

class DOPE_Score:
    '''
    This class contains methods to calculate dope without saving to save and load PDB files for every structure. Atoms in a biobox coordinate tensor are mapped to the coordinates in the modeller model directly. All chains of the molecule are scored.
    '''
    atom_map = {('ILE', 'CD1'):('ILE', 'CD')}

    def __init__(self, mol):
        '''
        :param biobox.Molecule mol: One example frame to gain access to the topology. Mol will also be used to save a temporary pdb file that will be reloaded in modeller to create the initial modeller Model.
        '''

        # set residues names with protonated histidines back to generic HIS name (needed by DOPE score function)
        testH = mol.data["resname"].values
        testH[testH == "HIE"] = "HIS"
        testH[testH == "HID"] = "HIS"
        _mol = deepcopy(mol)
        _mol.data["resname"] = testH

        alternate_residue_names = dict(CSS=('CYX',))
        atoms = ' '.join(list(_mol.data['name'].unique()))
        tmp_file = f'tmp{random_string()}.pdb'
        _mol.write_pdb(tmp_file, conformations=[0], split_struc=False)
        log.level(0, 0, 0, 0, 0)
        env = environ()
        env.libs.topology.read(file='$(LIB)/top_heav.lib')
        env.libs.parameters.read(file='$(LIB)/par.lib')
        self.fast_mdl = complete_pdb(env, tmp_file)
        os.remove(tmp_file)

        # all chains are scored
        self.fast_fs = selection(self.fast_mdl)
        self.fast_ss = self.fast_fs.only_atom_types(atoms)

        # atoms of mol, and index of the chain each belongs to (chains are numbered in order of appearance)
        atom_residue = _mol.get_data(columns=['name', 'resname', 'resid', 'chain'])
        atom_chain_index = []
        for i in range(len(atom_residue)):
            if i == 0:
                chain_index = 0
            elif atom_residue[i, 3] != atom_residue[i-1, 3]:
                chain_index += 1

            atom_chain_index.append(chain_index)

        # index of the chain each residue of the modeller model belongs to
        residue_chain_index = {}
        for chain_index, chain in enumerate(self.fast_mdl.chains):
            for residue in chain.residues:
                residue_chain_index[residue.index] = chain_index

        n_chains = atom_chain_index[-1] + 1
        if len(self.fast_mdl.chains) != n_chains:
            raise ValueError(f"mol has {n_chains} chains, whereas modeller reads {len(self.fast_mdl.chains)} of them")

        # modeller numbers residues consecutively across chains. For each chain, the offset
        # between the residue numbers of mol and those of modeller is given by its first atom.
        first_resid = {}
        for i in range(len(atom_residue)):
            if atom_chain_index[i] not in first_resid:
                first_resid[atom_chain_index[i]] = atom_residue[i, 2]

        offsets = {}
        for j in self.fast_ss:
            chain_index = residue_chain_index[j.residue.index]
            if chain_index not in offsets:
                offsets[chain_index] = first_resid[chain_index] - j.residue.index

        # position in mol of each atom, identified by its chain, residue number, residue name and atom name
        atom_index = {}
        for i in range(len(atom_residue)):
            key = (atom_chain_index[i], atom_residue[i, 2], atom_residue[i, 1], atom_residue[i, 0])
            if key in atom_index:
                raise ValueError(f"atom {atom_residue[i, 0]} of residue {atom_residue[i, 1]} {atom_residue[i, 2]}, chain '{atom_residue[i, 3]}', appears more than once in mol")

            atom_index[key] = i

        # for each atom scored by modeller, find the atom of mol providing its coordinates
        atom_order = []
        for j in self.fast_ss:
            chain_index = residue_chain_index[j.residue.index]
            resid = j.residue.index + offsets[chain_index]

            # names under which the atom may appear in mol
            candidates = []
            for j_residue_name in alternate_residue_names.get(j.residue.name, (j.residue.name,)):
                candidates.append((j_residue_name, j.name))
                if (j_residue_name, j.name) in self.atom_map:
                    candidates.append(self.atom_map[(j_residue_name, j.name)])

            found = None
            for residue_name, atom_name in candidates:
                key = (chain_index, resid, residue_name, atom_name)
                if key in atom_index:
                    found = atom_index[key]
                    break

            if found is None:
                raise ValueError(f"cannot find atom {j.name} of residue {j.residue.name} {resid} (chain number {chain_index+1}) in mol. "
                                 "Try adding a mapping to DOPE_Score.atom_map")

            atom_order.append(found)

        self.fast_atom_order = atom_order
        self.cg = ConjugateGradients()

    def _set_coordinates(self, frame):
        '''
        Pass the coordinates of a conformation to the modeller model. Atoms that are not in the frame are rebuilt by modeller from internal coordinates.

        :param numpy.ndarray frame: shape [N, 3]
        '''

        self.fast_fs.unbuild()
        for i, j in enumerate(self.fast_ss):
            j.x, j.y, j.z = frame[self.fast_atom_order[i], :]

        self.fast_mdl.build(build_method='INTERNAL_COORDINATES', initialize_xyz=False)

    def get_dope(self, frame, refine=False):
        '''
        Get the dope score. Injects coordinates into modeller and uses `mdl.build(build_method='INTERNAL_COORDINATES', initialize_xyz=False)` to reconstruct missing atoms.
        If a error is thrown by modeller or at any stage, we just return a fixed large value of 1e10.
        
        :param numpy.ndarray frame: shape [N, 3]
        :param bool refine: (default: False) If True, relax the structures using a maximum of 50 steps of ConjugateGradient descent
        :returns: Dope score as calculated by modeller. If error is thrown we just simply return 1e10.
        :rtype: float
        '''
        
        # expect coords to be shape [N, 3] use .cpu().numpy().copy() before passing here and make sure it is scaled correctly
        try:
            frame = frame.astype(float)
            self._set_coordinates(frame)
            if refine == 'both':
                with ShutUp():
                    dope_unrefined = self.fast_fs.assess_dope()
                    self.cg.optimize(self.fast_fs, max_iterations=50)
                    dope_refined = self.fast_fs.assess_dope()
                    return dope_unrefined, dope_refined
            with ShutUp():
                if refine:
                    self.cg.optimize(self.fast_fs, max_iterations=50)
                    
                dope_score = self.fast_fs.assess_dope()

            return dope_score
        except Exception:
            return 1e10
        
    def get_all_dope(self, coords, refine=False):
        '''
        Expect a array of frames. return array of DOPE score value.
        
        :param numpy.ndarray coords: shape [B, N, 3]
        :param bool refine: (default: False) If True, relax the structures using a maximum of 50 steps of Conjugate Gradient descent
        :returns: float array shape [B]
        :rtype: np.ndarray
        '''
        
        # expect coords to be shape [B, N, 3] use .cpu().numpy().copy() before passing here and make sure it is scaled correctly
        dope_scores = []
        for frame in coords:
            frame = frame.astype(float)
            self._set_coordinates(frame)

            if refine:
                self.cg.optimize(self.fast_fs, max_iterations=50)
                
            dope_scores.append(self.fast_fs.assess_dope())
            
        return np.array(dope_scores)


def set_global_score(score, kwargs):
    '''
    Make score a global variable.
    This is used when initializing a multiprocessing process.
    '''
    
    global worker_dope_score
    worker_dope_score = score(**kwargs)  # mol = mol, data_dir=data_dir, **kwargs)


def process_dope(coords, kwargs):
    '''
    Worker function for multiprocessing class
    '''
    
    return worker_dope_score.get_dope(coords,**kwargs)


class Parallel_DOPE_Score:
    '''
    a multiprocessing class to get modeller DOPE scores.
    A typical use case would looke like::

      score_class = Parallel_DOPE_Score(mol, **kwargs)
      results = []
      for frame in coordinates_array:
          results.append(score_class.get_score(frame))
      .... # DOPE will be calculated asynchronously in background
      #to retrieve the results
      results = np.array([r.get() for r in results])
    '''
    
    def __init__(self, mol, processes=-1, context='spawn', **kwargs):
        '''
        :param biobox.Molecule mol: biobox molecule containing one example frame of the protein to be analysed. This will be passed to DOPE_Score class instances in each thread.
        :param int processes: (default: -1) Number of processes argument to pass to multiprocessing.pool. This controls the number of threads created.
        :param \*\*kwargs: additional kwargs will be passed multiprocesing.pool during initialisation.
        '''
        
        # set a number of processes as user desires, capped on number of CPUs
        if processes > 0:
            processes = min(processes, os.cpu_count())
        else:
            processes = os.cpu_count()
        self.processes = processes
        self.mol = deepcopy(mol)
        score = DOPE_Score
        ctx = get_context(context)
        self.pool = ctx.Pool(processes=processes, initializer=set_global_score,
                         initargs=(score, dict(mol=mol)),
                         **kwargs)
        self.process_function = process_dope

    def __reduce__(self):
        return (self.__class__, (self.mol, self.processes))

    def get_score(self, coords, **kwargs):
        '''
        :param np.array coords: # shape (N, 3) numpy array
        '''
        
        # is copy necessary?
        return self.pool.apply_async(self.process_function, (coords.copy(), kwargs))

    def _close(self):
        if self.pool:
            self.pool.close() 
            self.pool.join() 
            self.pool = None