"""Force-field validity: bond and angle strain against the harmonic terms of ff14SB.

Each backbone bond and angle is expressed as a displacement in units of one thermal
fluctuation at 298 K,

    z_ff = (value - equilibrium) / sqrt(kT / k)

so ``|z_ff| <= 1`` is an ordinary thermal excursion. Parameters are read out of the
OpenMM system rather than tabulated, so the criterion is whatever force field was used.

Only backbone (N, CA, C, O) terms are scored; side chains placed by
:mod:`molearn.refinement` sit at ideal geometry and would dilute the measurement.
Units: positions in nm (OpenMM's unit) on input, energies in kJ/mol on output; the
reference geometry of :func:`reference_values` is reported in Angstrom and degrees.

Covered: ``HarmonicBondForce`` and ``HarmonicAngleForce``. Torsions live in
``PeriodicTorsionForce`` with no single force constant, so peptide planarity is measured
separately by :func:`molearn.scoring.geometry_score.non_planar_peptides`.
"""
import numpy as np

#: kT at 298 K, kJ/mol
KT_298 = 2.4779
BACKBONE = ("N", "CA", "C", "O")
BOND_TYPES = ("N-CA", "CA-C", "C-O", "C-N")
#: ``O-C-N`` spans the peptide bond and is easy to miss; omitting it would leave those
#: angle terms unlabelled (``"other"`` in :func:`term_kinds`).
ANGLE_TYPES = ("N-CA-C", "CA-C-N", "C-N-CA", "CA-C-O", "O-C-N")


def _bond_kind(n1, n2, same_residue):
    if same_residue:
        for cand in ("N-CA", "CA-C", "C-O"):
            a, b = cand.split("-")
            if (n1, n2) in ((a, b), (b, a)):
                return cand
    elif {n1, n2} == {"C", "N"}:
        return "C-N"
    return None


def _angle_kind(names):
    fwd, rev = "-".join(names), "-".join(names[::-1])
    if fwd in ANGLE_TYPES:
        return fwd
    return rev if rev in ANGLE_TYPES else None


def backbone_term_indices(topology):
    """Atom indices of backbone heavy atoms."""
    return {a.index for a in topology.atoms() if a.name in BACKBONE}


def harmonic_params(system, topology):
    """Backbone harmonic terms tagged with their term type.

    :returns: ``(bonds, angles)`` where ``bonds`` are
        ``(p1, p2, r0_nm, k, kind)`` and ``angles`` are ``(p1, p2, p3, t0_rad, k, kind)``,
        in OpenMM's units: ``r0`` in nm and bond ``k`` in kJ/mol/nm^2, ``t0`` in radians and
        angle ``k`` in kJ/mol/rad^2.
        ``kind`` is ``None`` for terms that match no recognised backbone type.
    """
    import openmm

    bb = backbone_term_indices(topology)
    atoms = list(topology.atoms())
    name = {a.index: a.name for a in atoms}
    res = {a.index: a.residue.index for a in atoms}
    bonds, angles = [], []
    for force in system.getForces():
        if isinstance(force, openmm.HarmonicBondForce):
            for i in range(force.getNumBonds()):
                p1, p2, r0, k = force.getBondParameters(i)
                if p1 in bb and p2 in bb:
                    bonds.append((
                        p1, p2,
                        r0.value_in_unit(openmm.unit.nanometer),
                        k.value_in_unit(openmm.unit.kilojoule_per_mole
                                        / openmm.unit.nanometer ** 2),
                        _bond_kind(name[p1], name[p2], res[p1] == res[p2]),
                    ))
        elif isinstance(force, openmm.HarmonicAngleForce):
            for i in range(force.getNumAngles()):
                p1, p2, p3, t0, k = force.getAngleParameters(i)
                if p1 in bb and p2 in bb and p3 in bb:
                    angles.append((
                        p1, p2, p3,
                        t0.value_in_unit(openmm.unit.radian),
                        k.value_in_unit(openmm.unit.kilojoule_per_mole
                                        / openmm.unit.radian ** 2),
                        _angle_kind((name[p1], name[p2], name[p3])),
                    ))
    return bonds, angles


def term_kinds(terms):
    """Per-term type labels, aligned with the arrays :func:`strain` returns."""
    return np.array([t[-1] if t[-1] is not None else "other" for t in terms])


def reference_values(system, topology):
    """Equilibrium value and thermal width per term type.

    Bonds: ``eq`` and ``thermal_width`` in Angstrom, ``k`` in kJ/mol/Angstrom^2. Angles:
    ``eq`` and ``thermal_width`` in degrees, ``k`` in kJ/mol/degree^2. ff14SB parameters
    vary slightly by residue, so the median over instances is reported.
    """
    bonds, angles = harmonic_params(system, topology)

    def summarise(terms, is_angle):
        acc = {}
        for t in terms:
            kind = t[-1]
            if kind is None:
                continue
            eq, k = t[-3], t[-2]
            if is_angle:
                eq, k = np.degrees(eq), k * (np.pi / 180.0) ** 2
            else:
                eq, k = eq * 10.0, k / 100.0
            acc.setdefault(kind, []).append((eq, k))
        out = {}
        for kind, vals in acc.items():
            v = np.array(vals, dtype=float)
            eq, k = float(np.median(v[:, 0])), float(np.median(v[:, 1]))
            out[kind] = {"eq": eq, "k": k,
                         "thermal_width": float(np.sqrt(KT_298 / k)),
                         "n_terms": len(vals)}
        return out

    return summarise(bonds, False), summarise(angles, True)


def strain(positions_nm, bonds, angles):
    """Per-term harmonic strain energy.

    :param positions_nm: ``[n_atoms, 3]`` positions in nm, the unit of the parameters from
        :func:`harmonic_params`.
    :returns: ``(e_bond, e_angle)``, per-term energies in kJ/mol.
    """
    x = np.asarray(positions_nm)
    b = np.array([(t[0], t[1]) for t in bonds], dtype=int)
    r0 = np.array([t[2] for t in bonds])
    kb = np.array([t[3] for t in bonds])
    r = np.linalg.norm(x[b[:, 0]] - x[b[:, 1]], axis=1)
    e_bond = 0.5 * kb * (r - r0) ** 2

    a = np.array([(t[0], t[1], t[2]) for t in angles], dtype=int)
    t0 = np.array([t[3] for t in angles])
    ka = np.array([t[4] for t in angles])
    v1 = x[a[:, 0]] - x[a[:, 1]]
    v2 = x[a[:, 2]] - x[a[:, 1]]
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    e_angle = 0.5 * ka * (np.arccos(np.clip(cos, -1, 1)) - t0) ** 2
    return e_bond, e_angle


def strain_summary(e, prefix, kinds=None):
    """Outlier fractions at two thresholds, pooled and optionally per term type.

    For a harmonic term ``E/kT = z_ff^2 / 2``, so ``E > n kT`` is ``|z_ff| > sqrt(2n)``:

    * ``5 kT``  -> ``|z_ff| > 3.16``: strained but thermally reachable.
    * ``10 kT`` -> ``|z_ff| > 4.47``: rarely reached at equilibrium.

    :param e: per-term energies in kJ/mol, from :func:`strain`.
    :returns: dict of ``{prefix}_*`` statistics: ``median_kJ``, ``mean_kJ`` and ``max_kJ``
        (kJ/mol), ``mean_abs_zff`` (thermal widths, dimensionless), ``frac_over_5kT`` and
        ``frac_over_10kT`` (fractions of terms); with ``kinds``, also ``{prefix}_by_term``.
    """
    def stats(x):
        return {"median_kJ": float(np.median(x)), "mean_kJ": float(np.mean(x)),
                "max_kJ": float(np.max(x)),
                "mean_abs_zff": float(np.mean(np.sqrt(2 * x / KT_298))),
                "frac_over_5kT": float((x > 5 * KT_298).mean()),
                "frac_over_10kT": float((x > 10 * KT_298).mean()),
                "n_terms": int(x.size)}

    e = np.asarray(e, dtype=float)
    pooled = stats(e)
    out = {f"{prefix}_{k}": v for k, v in pooled.items() if k != "n_terms"}
    out[f"{prefix}_n_terms"] = pooled["n_terms"]
    if kinds is not None:
        kinds = np.asarray(kinds)
        out[f"{prefix}_by_term"] = {
            str(k): stats(e[kinds == k]) for k in sorted(set(kinds.tolist()))
            if (kinds == k).any()
        }
    return out


def forcefield_summary(positions_nm, system, topology):
    """Bond and angle outlier statistics for one structure.

    :param positions_nm: ``[n_atoms, 3]`` positions in nanometres.
    """
    bonds, angles = harmonic_params(system, topology)
    e_bond, e_angle = strain(positions_nm, bonds, angles)
    out = strain_summary(e_bond, "bond", term_kinds(bonds))
    out.update(strain_summary(e_angle, "angle", term_kinds(angles)))
    return out
