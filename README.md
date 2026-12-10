# Two-dimensional Z2 lattice gauge theory with QAOA: a from-scratch reproduction

A classical-simulation reproduction of

> L. Lumia, P. Torta, G. B. Mbeng, G. E. Santoro, E. Ercolessi, M. Burrello, M. M. Wauters,
> *Two-dimensional Z2 lattice gauge theory on a near-term quantum simulator: variational quantum
> optimization, confinement, and topological order*, PRX Quantum **3**, 020320 (2022).
> DOI: [10.1103/PRXQuantum.3.020320](https://doi.org/10.1103/PRXQuantum.3.020320) | [arXiv:2112.11787](https://arxiv.org/abs/2112.11787)

The paper has no public code, so everything here was written from scratch from the paper's description.
Every quantum circuit is run on a classical simulator; no quantum hardware was used.

Written by Pranjal Gangwani (BITS Pilani, K K Birla Goa Campus) as part of a research project.

---

## Contents

1. [Overview in one page](#1-overview-in-one-page)
2. [Physics background](#2-physics-background)
3. [What I did](#3-what-i-did)
4. [Results](#4-results)
5. [My own method: gauge-invariant states from cycle spaces](#5-my-own-method-gauge-invariant-states-from-cycle-spaces)
6. [How this differs from the paper](#6-how-this-differs-from-the-paper)
7. [What I learnt](#7-what-i-learnt)
8. [Limitations and open items](#8-limitations-and-open-items)
9. [How to run everything](#9-how-to-run-everything)
10. [Repository layout](#10-repository-layout)
11. [Requirements, citation, licence](#11-requirements-citation-licence)

---

## 1. Overview in one page

**The question.** Can a shallow variational circuit (QAOA) prepare the ground state of a 2D Z2 lattice
gauge theory, and does that state show the physics we expect: a confined phase, a deconfined phase and
topological order?

**What this repo contains.**

- The Z2 lattice gauge Hamiltonian with its Gauss-law constraint, on a 12-qubit open lattice and on the
  paper's 18-qubit lattice (3x3 periodic).
- A QAOA circuit and classical optimizer, checked against exact diagonalization.
- Wilson-loop scans that show confinement turning into deconfinement as the coupling `h` grows, on
  lattices up to L = 4, where the 32 link qubits are only reachable through the paper's duality.
- The four topological ground states of the periodic lattice and a Kitaev-Preskill topological
  entanglement entropy calculation.
- My own way of building the gauge-invariant subspace directly from graph theory (cycle spaces),
  validated against brute force and compared with the paper's dual picture.
- A test suite, result files (`*.json`) and the verification plots (`*.png`).

**Headline numbers** (from `scan_results.json`, 12-qubit lattice, nine values of `h`):

- QAOA fidelity with the exact ground state is at least **0.9985** everywhere, and above 0.9999 for
  h <= 1.
- The QAOA energy is within **0.8%** of exact at every `h` (largest relative error at h = 0.2, where
  the energy itself is tiny); for h >= 0.6 it is within 0.4%.
- The single-plaquette Wilson loop agrees with exact to within 0.004 at every `h`.
- On the 3x3 periodic lattice my cycle-space method reduces the physical space from
  2^18 = **262,144** to 2^10 = **1,024** states.

**What is mine and what is the paper's.** The physics, the model and the QAOA design come from the
paper. The code, the cycle-space construction of the physical subspace, the validation and the
multi-size Wilson scripts are my own work. See [section 6](#6-how-this-differs-from-the-paper) for the
precise split.

---

## 2. Physics background

This section is short on purpose, so a reader does not need to open the paper to follow the rest.

### The model

A Z2 gauge theory puts one qubit on each **link** of a square lattice. The Hamiltonian has two parts:

- an **electric term** `H_E`, which flips individual links and gives flux lines an energy cost, and
- a **magnetic term** `H_B`, a product of four Pauli-Z operators around each plaquette.

The total is `H = H_E + h * H_B`, where `h` sets which term wins. The exact normalisations are in
`hamiltonian.py`.

### Gauss's law

Not every state of the link qubits is physical. At every vertex a **Gauss-law constraint** must hold:
in the repo's basis, the links in the excited state that meet at a vertex must number an even count, so
the excited links form **closed loops** (flux lines that never end). Both `H_E` and `H_B` commute with
all the Gauss-law operators, which is checked in `hamiltonian.py`. This is why QAOA built from these two
terms stays inside the physical subspace.

### Confinement and deconfinement (Wilson loops)

A **Wilson loop** `W(a x b)` is the expectation value of the product of link operators around an
`a x b` rectangle. How it shrinks with the loop size diagnoses the phase:

- **Area law**, `W ~ exp(-sigma * area)`: confined phase, small `h`.
- **Perimeter law**, `W ~ exp(-mu * perimeter)`: deconfined phase, large `h`.

On the dual lattice the model is a 2D transverse-field Ising model, and the transition sits at
`h_c ~ 3.04438`. That value appears in every scan in this repo.

### Topological order

On a torus (periodic boundaries) the deconfined phase has **four degenerate ground states**, labelled by
the flux through the two non-contractible loops. They are told apart by 't Hooft loops. The
**topological entanglement entropy**, measured by the Kitaev-Preskill combination of subregion entropies,
equals `gamma = ln 2 ~ 0.693` for a Z2 gauge theory in the deconfined phase and goes to zero in the
confined phase.

### QAOA

QAOA prepares a state by alternating two evolutions, `exp(-i beta H_E)` (the mixer) and `exp(-i gamma H_B)`
(the problem term), for `P` layers. The `2P` times are variational parameters, optimised classically to
minimise the energy. The paper's point is that very few parameters reach very high fidelity, and the same
parameters can be reused across the four topological sectors.

---

## 3. What I did

In order, with the script that does each step:

1. **Lattice geometry** (`lattice.py`). Links, vertices and plaquettes for open and periodic square lattices.
2. **Hamiltonian and constraint** (`hamiltonian.py`). Builds `H_E`, `H_B` and the Gauss-law operators,
   and checks that `H` commutes with every Gauss-law operator.
3. **Exact reference** (`exact_diag.py`). Brute-force diagonalization of the 12-qubit lattice. Every
   QAOA result below is judged against this.
4. **QAOA circuit and optimizer** (`qaoa_circuit.py`, `optimize.py`). Builds the layered circuit and
   minimises the energy with SciPy's COBYLA optimizer. Each run uses several random starting points (angles
   drawn uniformly from [0, pi]) and keeps the best result. The 12-qubit scan uses P = 3 layers and the
   18-qubit demo uses P = 4. The circuit is decomposed once into native one- and two-qubit gates before
   optimizing, which made each energy evaluation about a thousand times faster (see section 7).
5. **Observables** (`observables.py`). Wilson loops, plaquette and boundary loops, fidelity.
6. **The 18-qubit lattice** (`physical_basis.py`, `qaoa_18qubit_demo.py`). The paper's actual lattice,
   made tractable by my cycle-space construction (section 5). The QAOA demo takes about 33 minutes at P = 4 and about 2.2 hours at P = 5 on my laptop.
7. **Larger lattices through duality** (`tfim_dual.py`, `wilson_scan_multisize.py`). L = 4 means 32 link
   qubits, too large for direct simulation, so the dual transverse-field Ising model (16 spins) is used.
8. **Topological sectors and entropy** (`topological_sectors.py`, `topo_entropy.py`). The four ground
   states on the torus and the Kitaev-Preskill entropy.
9. **Plots and tests** (`make_plots*.py`, `test_z2_lgt.py`).

---

## 4. Results

### 4.1 QAOA against exact diagonalization (12-qubit lattice)

From `scan_results.json`. "Error" is `E_QAOA - E_exact`; it is always positive, as it must be for a
variational energy.

| h | E exact | E QAOA | abs. error | rel. error | fidelity | 1 - fidelity |
|---|---|---|---|---|---|---|
| 0.2 | -0.019996 | -0.019839 | 1.57e-04 | 0.78% | 0.999987 | 1.3e-05 |
| 0.6 | -0.179657 | -0.179607 | 5.03e-05 | 0.03% | 0.999996 | 3.6e-06 |
| 1.0 | -0.497285 | -0.497187 | 9.82e-05 | 0.02% | 0.999993 | 6.5e-06 |
| 1.5 | -1.110629 | -1.109810 | 8.20e-04 | 0.07% | 0.999949 | 5.1e-05 |
| 2.0 | -1.952202 | -1.948787 | 3.42e-03 | 0.17% | 0.999764 | 2.4e-04 |
| 3.04438 | -4.352745 | -4.340342 | 1.24e-02 | 0.28% | 0.999203 | 8.0e-04 |
| 4.0 | -7.132036 | -7.105207 | 2.68e-02 | 0.38% | 0.998490 | 1.5e-03 |
| 6.0 | -13.952129 | -13.924012 | 2.81e-02 | 0.20% | 0.998901 | 1.1e-03 |
| 9.0 | -25.207638 | -25.167705 | 3.99e-02 | 0.16% | 0.998955 | 1.0e-03 |

What this shows:

- **Fidelity is highest in the confined phase** (1 - F below 2e-5 for h <= 1) and **dips in and just
  beyond the critical region**, with the minimum of 0.99849 at h = 4. Near a phase transition the ground
  state has the longest-range correlations, so a shallow circuit with few parameters has the hardest
  job there.
- **Absolute energy error grows with `h`** because the energy scale grows with `h`. The relative error
  stays below 0.4% from h = 0.6 upward. The 0.78% at h = 0.2 is a relative error on an energy of only
  -0.02.
- At h = 3.04438, the critical point of the dual Ising model, the fidelity is still 0.9992.

### 4.2 Wilson loops, QAOA against exact (12-qubit lattice)

`W_plaq` is the single-plaquette loop; `W_bnd` is the loop around the lattice boundary, the largest
loop on this lattice.

| h | W_plaq exact | W_plaq QAOA | W_bnd exact | W_bnd QAOA |
|---|---|---|---|---|
| 0.2 | 0.0500 | 0.0494 | 0.0000 | -0.0000 |
| 0.6 | 0.1494 | 0.1494 | 0.0009 | 0.0008 |
| 1.0 | 0.2472 | 0.2470 | 0.0068 | 0.0074 |
| 1.5 | 0.3651 | 0.3657 | 0.0305 | 0.0326 |
| 2.0 | 0.4749 | 0.4729 | 0.0805 | 0.0829 |
| 3.04438 | 0.6641 | 0.6606 | 0.2612 | 0.2239 |
| 4.0 | 0.7815 | 0.7780 | 0.4486 | 0.4028 |
| 6.0 | 0.9031 | 0.9015 | 0.7157 | 0.6984 |
| 9.0 | 0.9608 | 0.9596 | 0.8747 | 0.8660 |

The small plaquette loop is reproduced to within 0.004 everywhere. The large boundary loop is the harder
observable: the QAOA value is off by 0.037 at h = 3.04438 and 0.046 at h = 4, which is exactly where the
fidelity is lowest. Large loops are sensitive to the long-range part of the wavefunction, which the
shallow circuit captures least well. Fidelity can be 0.999 while a large-loop observable is still off by
more than 10%.

![QAOA verification](z2_lgt_qaoa_verification.png)

### 4.3 Confinement to deconfinement on larger lattices

From `wilson_multisize_results.json`: L = 3 (shapes 1x1, 1x2, 2x2) and L = 4 (shapes 1x1, 1x2, 1x3, 2x2,
2x3, 3x3), at eight values of `h`.

L = 4, selected values:

| h | W(1x1) | W(1x2) | W(2x2) | W(3x3) |
|---|---|---|---|---|
| 0.5 | 0.1253 | 0.01828 | 4.75e-04 | 1.97e-06 |
| 1.0 | 0.2527 | 0.07378 | 7.62e-03 | 2.79e-04 |
| 2.0 | 0.5274 | 0.3139 | 0.1344 | 0.0511 |
| 3.04438 | 0.8740 | 0.8045 | 0.7285 | 0.6432 |
| 6.0 | 0.9843 | 0.9762 | 0.9680 | 0.9528 |
| 9.0 | 0.9935 | 0.9902 | 0.9869 | 0.9805 |

Reading the table:

- At h = 0.5 the 3x3 loop is 1.97e-06 while the 1x1 loop is 0.125. The loop collapses with area,
  which is the **area law of the confined phase**.
- At h = 9 all six loops lie between 0.98 and 0.994. The loop barely cares about its size, so only the
  **perimeter law** survives: the **deconfined phase**.
- At h = 3.04438 the 3x3 loop is 0.643, a middle regime where neither limit holds.

A least-squares fit of `ln W = c - sigma * area - mu * perimeter` to the six L = 4 shapes gives a
string tension `sigma` of about 0.69, 0.38, 0.18 and 0.04 at h = 0.5, 1, 1.5 and 2, and a value
indistinguishable from zero (|sigma| < 0.005) at h = 3.04438 and above. This is a quick fit of the stored
values to show the trend, not a precision estimate; with six loops and three parameters it should not be
quoted beyond that.

![Wilson loop scaling](wilson_multisize_verification.png)

L = 5 (50 qubits) is discussed in the paper's setting but is not run here; see
[limitations](#8-limitations-and-open-items).

### 4.4 Topological sectors and topological entanglement entropy

`topological_sectors.py` builds the four degenerate ground states of the periodic lattice in the
deconfined phase. `topo_entropy.py` computes the Kitaev-Preskill combination

`S_topo = S_A + S_B + S_C - S_AB - S_BC - S_AC + S_ABC = -gamma`

with the expected value `gamma = ln 2 ~ 0.6931` in the deconfined phase, and the results are stored in
`topo_entropy_results.json`.

These are computed on the exact ground state of the 3x3 periodic (18-qubit) lattice, not on a QAOA state.
The exact state is rebuilt from the cycle-space ground state by a fast Walsh-Hadamard transform, which I
validated against brute-force diagonalization on the 2x2 lattice. The tripartition uses 2 link qubits per
region (6 in total), matching the region sizes the paper reports. The paper's exact region geometry is
not given in the text, so the choice of regions is mine and the numbers may differ from the paper's in
detail.

Results from `topo_entropy_results.json`. Here S_topo = -gamma, so the expected deconfined value is
-ln 2 = -0.6931.

| h | S_topo | gamma = -S_topo | fraction of ln 2 |
|---|---|---|---|
| 0.5 | -0.0012 | 0.0012 | 0.2% |
| 1.0 | -0.0140 | 0.0140 | 2.0% |
| 1.5 | -0.0600 | 0.0600 | 9% |
| 2.0 | -0.1749 | 0.1749 | 25% |
| 3.04438 | -0.5226 | 0.5226 | 75% |
| 4.0 | -0.6288 | 0.6288 | 91% |
| 6.0 | -0.6734 | 0.6734 | 97% |
| 9.0 | -0.6857 | 0.6857 | 99% |

The topological entropy is essentially zero in the confined phase (h = 0.5 and 1) and rises smoothly to
within about 1% of ln 2 at h = 9. At the critical coupling it has reached about 75% of the full value, so
the change is a crossover, not a sharp step, as expected for a small lattice. The entropy of the full 6-qubit
region, S_ABC, is 2.765 at h = 9, against 4 ln 2 = 2.773 which the paper gives for the deconfined phase
(within 0.3%). The three single-region
entropies S_A, S_B and S_C agree to about 1e-14 at every h, as the symmetry of the setup requires.

![Topological entropy](topo_entropy_verification.png)

### 4.5 The 18-qubit lattice

`qaoa_18qubit_demo.py` runs QAOA on the paper's 3x3 periodic lattice (18 link qubits) using the 1,024-state physical basis from section 5. It ran in 1,964 s (about 33 minutes) on my laptop.

Result at h = 1.0 with P = 4 layers and 6 random restarts:

| Quantity | Value |
|---|---|
| E_QAOA (best of 6 restarts) | -1.127917 |
| E_exact (cycle-space reduced diagonalization) | -1.131367 |
| Gap E_QAOA - E_exact | 0.003450 (always >= 0, as it must be) |
| Relative gap | 0.305% |
| <A_v> (Gauss-law operator), range over all vertices | 1.0000000000 to 1.0000000000 |

The six restarts reached energies between -1.044 and -1.128, so the result depends visibly on the starting
point and the best-of-six choice matters. The Gauss-law check confirms that the circuit stays in the
physical sector even though nothing in the optimization forces it to. I did not record the fidelity for this
run, only the energy.

**Fidelity at P = 5.** `qaoa_18qubit_fidelity.py` repeats the run with P = 5 layers and also computes the
fidelity with the exact ground state. The exact state is rebuilt in the full 2^18-dimensional space, and a
check confirms it has the exact energy (-1.131367) before the overlap is used. Result at h = 1.0, 6 random
restarts (saved in `qaoa_18qubit_p5_h1.0.json`):

| Quantity | Value |
|---|---|
| E_QAOA (best of 6 restarts) | -1.127792 |
| E_exact | -1.131367 |
| Relative gap | 0.316% |
| Fidelity with the exact ground state | 0.999657 |
| 1 - F | 3.4e-4 |
| Wall time | 7,832 s (about 2.2 hours) |

The paper reports 1 - F below 1e-3 at 18 qubits once P >= 5. My P = 5 run is consistent with that: it
reaches 3.4e-4. Two caveats. This is one coupling only, h = 1.0, which is in the confined phase where
the ground state is easiest; the harder region near the transition is not tested at 18 qubits. And one of
the six restarts got stuck (E = +0.254, far above the others), which is a reminder that COBYLA from random
starts is less reliable than the paper's BFGS with 100 starts. The energy gap at P = 5 (0.316%) is not
lower than at P = 4 (0.305%), because the best of six restarts is a noisy choice; the fidelity is the more
informative number here.

### 4.6 Comparison with the paper

The paper reports high fidelities from a small number of parameters, a confinement-deconfinement
crossover visible in Wilson loops and topological entropy on a small lattice, and one optimal solution
that works across all four topological sectors. The results above show the same qualitative behaviour. I compared trends, not
digitised values from the paper's figures, so I do not claim numerical agreement beyond that. Two
differences in setup matter when reading the numbers: the paper's main sweeps use P = 6 layers, BFGS
and 100 random starts, while I use P = 3 (12 qubits) or P = 4 and 5 (18 qubits), COBYLA and 6 restarts; and the
paper's headline infidelity target (1 - F < 1e-3 for P >= 5 at 18 qubits) is for the 3x3 periodic
lattice, whereas my fidelity scan is on the 12-qubit open lattice.

---

## 5. My own method: gauge-invariant states from cycle spaces

### The idea

The qubits live on the links of the lattice graph. The Gauss-law constraint says the excited links form
closed loops. In graph theory, the sets of edges that form closed loops (every vertex touches an even
number of them) are exactly the **cycle space** of the graph over GF(2), where two edge sets combine by
XOR. So the physical Hilbert space is the cycle space.

### The construction (`physical_basis.py`)

1. Build a **BFS spanning tree** of the lattice graph.
2. Each edge not in the tree (a *chord*) closes exactly one loop with the tree path between its ends.
   That gives one **fundamental cycle** per chord.
3. XOR every subset of the `k` fundamental cycles together. Each subset is one physical basis state.
   The code asserts that all of them are distinct.
4. Build the Hamiltonian only on these `2^k` states.

The count is `2^k` with `k = E - V + 1` (the cyclomatic number of the graph: edges minus vertices plus one).

| Lattice | Links E | Vertices V | k = E - V + 1 | Physical states | Full space | Reduction |
|---|---|---|---|---|---|---|
| 12 links, open | 12 | 9 | 4 | 16 | 4,096 | 256x |
| 3x3 periodic | 18 | 9 | 10 | 1,024 | 262,144 | 256x |

### Validation

For the 12-link lattice the ground-state energy from the reduced basis matches brute-force
diagonalization of the full space (differences below 1e-8 at h = 0, 1, 3.04438 and 6). Run
`python physical_basis.py` to reproduce this.

I also cross-checked it against the paper's own construction, the dual transverse-field Ising model
(`tfim_dual.py`), which shares no code with the cycle-space method. On the 18-qubit lattice at
h = 0.5, 1, 2, 3.04438 and 6, and again at L = 4 (32 link qubits), the two ground-state energies agree to
better than 1e-8. Run `python tfim_dual.py` to reproduce this.

### Why it is useful

- It needs no assumption about the lattice other than that it is a connected graph, so it works on
  non-planar and irregular lattices where no simple dual exists.
- It turns the 18-qubit problem into a 1,024-dimensional one, small enough for QAOA in minutes.
- It makes the gauge constraint an exact property of the basis, not something checked afterwards.

### How it relates to the paper's approach

The paper maps the model to a transverse-field Ising model on the dual lattice, with one qubit per
plaquette (L^2 qubits instead of 2L^2), where gauge invariance is automatic. The cycle-space method
reaches the same physical subspace by a different route: it keeps the link qubits and restricts to the
gauge-invariant states. It reduces the space somewhat less than the dual picture, but it gives identical
energies and does not need a planar dual lattice.

**This is an independent derivation of a known equivalence, not a new result.** The paper itself describes
the ground state as a superposition of closed flux loops, and the duality gives the same reduction. I
derived it separately, implemented it, and checked it against both brute force and the dual model.

---

## 6. How this differs from the paper

| Aspect | The paper | This repo |
|---|---|---|
| Code | Not public | Written from scratch from the paper's description |
| Execution | Circuits designed for near-term hardware; numerics on classical simulation | Classical simulation only; no hardware runs |
| Handling Gauss's law | QAOA built from gauge-invariant terms; dual Ising picture for larger systems | Same QAOA structure; **plus** a direct cycle-space construction of the physical basis (section 5) |
| Lattices | Small lattices, including the 18-qubit periodic one | 12-qubit open and 18-qubit periodic lattices directly; L = 3 and 4 Wilson scans, with L = 4 through the duality |
| Verification | Figures in the paper | Exact-diagonalization reference, a test suite (`test_z2_lgt.py`), JSON result files and verification plots |
| Circuit depth | Plaquette terms scheduled in parallel rounds: depth 13 per layer for open lattices (and periodic ones with an even side), 18 per layer for the 3x3 periodic lattice | Built from Qiskit `PauliEvolutionGate`s and decomposed into native gates; `qaoa_circuit.py` prints the resulting depth. I did not implement the paper's hand-scheduled parallel layout |

---

## 7. What I learnt

**Physics**

- **Gauge invariance cuts the problem down enormously.** The physical space is 16 states out of 4,096 on
  the 12-link lattice and 1,024 out of 262,144 on the 18-link lattice. Respecting the symmetry exactly
  is far cheaper than ignoring it and projecting afterwards.
- **A high fidelity does not guarantee good observables.** At h = 3.04438 the fidelity is 0.9992, yet the
  large boundary Wilson loop is off by about 14% relative (0.224 against 0.261). Small loops are robust;
  large loops expose what the shallow circuit misses. The paper's choice to check Wilson loops and the
  topological entropy, not only the fidelity, is justified by this.
- **The hardest region for QAOA is near the transition.** The fidelity minimum sits at h = 4, just past
  the critical point, where correlations are longest.
- **Wilson loops show confinement directly.** On the L = 4 lattice the loop falls by almost five orders
  of magnitude between the smallest and largest loop at h = 0.5 (0.125 to 2e-06) and by only about 1.3%
  at h = 9 (0.9935 to 0.9805).
- **Topological order is a property of the whole state, not of any local operator.** The four sectors
  have the same local expectation values and are told apart only by non-contractible loops, and the
  topological entropy is the signal that cannot be seen locally.

**Methods**

- **The same physical subspace can be reached three ways**: brute-force projection, the dual Ising model
  and the cycle space of the graph. Agreement between routes that share no code is hard to get by
  accident, which makes it a strong check.
- **An exact reference is essential.** Every QAOA result is only meaningful relative to an exact
  diagonalization, and the exact code doubles as a test for everything built on top of it.
- **Scaling limits are real.** 32 and 50 qubits are out of reach for direct state-vector simulation, so
  larger sizes need a structural idea (here, the duality), not a bigger machine.
- **Reproducing a paper without its code forces every convention into the open**: the sign of each term,
  which basis the constraint is written in, how loops are ordered.
- **Simulation cost can hide in the library, not the physics.** Left as an opaque instruction with a symbolic
  time, Qiskit's `PauliEvolutionGate` was exponentiated as a dense matrix of the full operator on every
  evaluation, about 15 seconds each on 12 qubits, which made optimization impractical. Decomposing the
  circuit once into native one- and two-qubit gates, with the parameters still symbolic, brought it down to
  milliseconds (roughly 1000x faster). The 18-qubit run still took about 33 minutes at P = 4 and 2.2 hours at P = 5.

---

## 8. Limitations and open items

- All results come from classical simulation. Nothing here has been run on hardware or with a hardware
  noise model.
- The full QAOA scan over h is for the 12-qubit lattice. The 18-qubit lattice is run at a single coupling,
  h = 1.0, where QAOA is 0.305% above the exact energy; I did not scan it. Its fidelity at P = 5 is 0.99966 (section 4.5).
- The Wilson-loop scan covers L = 3 and L = 4. L = 5 (50 qubits) is not run.
- The string-tension fit in section 4.3 is a quick trend estimate with six loops and three parameters.
- The optimizer uses random restarts and keeps the best, and the restarts differ visibly (section 4.5), so
  QAOA numbers could change slightly with the random seed. I did not study this spread systematically.
- Fidelity at a fixed small P is not guaranteed to be high everywhere; the lowest value in the scan is
  0.9985 at h = 4, and large Wilson loops are less accurate than the fidelity suggests (section 4.2).

---

## 9. How to run everything

```bash
pip install numpy scipy matplotlib qiskit qiskit-aer pytest

python lattice.py                 # lattice geometry, open and periodic
python hamiltonian.py             # H_E, H_B, Gauss-law operators, check [A_v, H] = 0
python exact_diag.py              # brute-force diagonalization, 12 qubits
python qaoa_circuit.py            # build the QAOA ansatz circuit
python optimize.py                # QAOA optimization, 12 qubits
python observables.py             # small-lattice Wilson loop scan
python make_plots.py              # writes z2_lgt_qaoa_verification.png
python physical_basis.py          # cycle-space method; 18-qubit diagonalization
python qaoa_18qubit_demo.py       # QAOA on the 18-qubit lattice at P = 4 (about 33 minutes)
python wilson_scan_multisize.py   # L = 3 and 4 -> wilson_multisize_results.json
python make_plots_multisize.py    # writes wilson_multisize_verification.png
python topological_sectors.py     # the four topological ground states
python topo_entropy.py            # writes topo_entropy_results.json
python make_plots_topo_entropy.py # writes topo_entropy_verification.png
python qaoa_18qubit_fidelity.py   # 18 qubits at P = 5 with fidelity (about 2.2 hours)
python -m pytest test_z2_lgt.py   # test suite
```

Only the two 18-qubit QAOA scripts are slow (about 33 minutes and 2.2 hours on my laptop). The test suite (11 tests) passes in
about 7 seconds.

---

## 10. Repository layout

| File | What it does |
|---|---|
| `lattice.py` | Lattice geometry: links, vertices, plaquettes, open and periodic |
| `hamiltonian.py` | `H_E`, `H_B`, Gauss-law operators, commutation check |
| `exact_diag.py` | Brute-force diagonalization (12 qubits), the reference for QAOA |
| `qaoa_circuit.py` | The QAOA circuit |
| `optimize.py` | Classical optimizer for the QAOA parameters |
| `observables.py` | Wilson loops, plaquette and boundary loops, fidelity |
| `physical_basis.py` | **Cycle-space construction** of the gauge-invariant basis |
| `qaoa_18qubit_demo.py` | QAOA on the 3x3 periodic lattice (18 qubits) |
| `tfim_dual.py` | Dual transverse-field Ising model, used for larger lattices |
| `wilson_scan_multisize.py` | Wilson-loop scan for L = 3 and 4 |
| `topological_sectors.py` | The four topological ground states |
| `topo_entropy.py` | Kitaev-Preskill topological entanglement entropy |
| `make_plots.py`, `make_plots_multisize.py`, `make_plots_topo_entropy.py` | Figure scripts |
| `test_z2_lgt.py` | Test suite |
| `scan_results.json` | QAOA against exact, nine values of `h` (section 4.1 and 4.2) |
| `wilson_multisize_results.json` | Wilson loops, L = 3 and 4 (section 4.3) |
| `topo_entropy_results.json` | Topological entropy data (section 4.4) |
| `*_verification.png` | Verification figures embedded above |

---

## 11. Requirements, citation, licence

**Requirements.** Python 3.12 with numpy 2.4.6, scipy 1.17, matplotlib 3.10.9, qiskit 2.5.1 and qiskit-aer 0.17.2
(the versions I ran with); pytest for the tests.

**Citation.** If you use this code, please cite the original paper: Lumia et al., PRX Quantum **3**, 020320
(2022), [doi:10.1103/PRXQuantum.3.020320](https://doi.org/10.1103/PRXQuantum.3.020320).
