"""
qaoa_18qubit_fidelity.py
========================
Same run as qaoa_18qubit_demo.py, but also reports the FIDELITY with the exact
ground state, and takes the number of layers P from the command line.

Usage:   python qaoa_18qubit_fidelity.py          (P = 5, h = 1.0)
         python qaoa_18qubit_fidelity.py 4        (P = 4)
         python qaoa_18qubit_fidelity.py 5 4.0    (P = 5, h = 4.0)

The exact state is rebuilt in the full 2^18 space with the same
reconstruct_ambient_state() used by topo_entropy.py, so the overlap is taken
in the same basis as the QAOA circuit's statevector. A sanity check confirms
that this exact state really has the exact energy before the fidelity is
trusted.
"""

import sys
import json
import time
import numpy as np

from lattice import Lattice
from optimize import run_qaoa
from physical_basis import ground_state_reduced
from hamiltonian import full_hamiltonian
from topo_entropy import reconstruct_ambient_state

if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    h = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    lat = Lattice(Lx=3, Ly=3, pbc=True)
    print(f"QAOA (p={p}) on the {lat.n_qubits}-qubit 3x3 periodic lattice, h={h}\n")

    t0 = time.time()
    result = run_qaoa(lat, h, p, n_restarts=6, seed=7, maxiter=200, verbose=True)
    dt = time.time() - t0

    evals, _ = ground_state_reduced(lat, h, k=1)
    e_exact = float(evals[0])

    # exact ground state in the full space, and a check that it is right
    psi_exact = reconstruct_ambient_state(lat, h)
    H = full_hamiltonian(lat, h).to_matrix(sparse=True)
    e_check = float(np.real(np.vdot(psi_exact, H @ psi_exact)))
    print(f"\nSanity: <exact state|H|exact state> = {e_check:.6f} "
          f"(should equal E_exact = {e_exact:.6f})")
    assert abs(e_check - e_exact) < 1e-6, "exact state does not match exact energy"

    psi_qaoa = np.asarray(result["statevector"].data)
    fidelity = float(abs(np.vdot(psi_exact, psi_qaoa)) ** 2)

    out = {
        "p": p, "h": h, "n_restarts": 6, "seed": 7, "maxiter": 200,
        "wall_time_s": dt,
        "E_qaoa": float(result["energy"]), "E_exact": e_exact,
        "gap": float(result["energy"]) - e_exact,
        "relative_gap_percent": (float(result["energy"]) - e_exact) / abs(e_exact) * 100,
        "fidelity": fidelity, "infidelity": 1 - fidelity,
    }
    print(f"\nWall time: {dt:.1f} s")
    print(f"E_qaoa  = {out['E_qaoa']:.6f}")
    print(f"E_exact = {e_exact:.6f}")
    print(f"Relative gap: {out['relative_gap_percent']:.3f}%")
    print(f"Fidelity |<exact|QAOA>|^2 = {fidelity:.6f}   (1 - F = {1 - fidelity:.2e})")

    fname = f"qaoa_18qubit_p{p}_h{h}.json"
    with open(fname, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {fname}")
