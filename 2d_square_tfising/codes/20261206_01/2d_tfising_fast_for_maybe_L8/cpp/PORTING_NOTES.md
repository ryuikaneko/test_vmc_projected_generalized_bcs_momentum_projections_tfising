# Porting notes: Heisenberg VMC -> TFIM VMC

The C++ source in this directory was built from the structure of the supplied
`vmc_2d_heisenberg/projected_vmc_2d_mpi.cpp` rather than from the older TFIM
Python exact-enumeration scripts.

Main replacements:

1. **Intrinsic basis**
   - Heisenberg: twist4 SVD basis / optional exported `Bvec` basis.
   - TFIM: direct mVMC-compatible multi-twist classes
     `(channel, dx, dy, wx, wy)` with the Landau-gauge pi-flux sign and
     same-spin antisymmetry.

2. **Spin projection**
   - Heisenberg: exact `P_{S=0}` spin rotation quadrature.
   - TFIM: removed.  The TFIM symmetry is instead the discrete
     `P_{Z2,+}` sector.

3. **Z2 projection / sampler**
   - Heisenberg: exchange moves at fixed magnetization.
   - TFIM: only even `N_down` configurations are admitted; proposals flip two
     distinct spins.  This is the C++ analogue of the supplied mVMC pair-flip
     patch.

4. **Hamiltonian**
   - Heisenberg local estimator replaced by
     `-Gamma sum_i z_i - J sum_<ij> Psi(x with i,j flipped)/Psi(x)`.

5. **Spatial symmetry**
   - Retained exact translation and C4v group generation.
   - Default is full `P_{k=0} P_{A1(C4v)}`.

6. **Optimization gauge**
   - mVMC fixes one `OrbitalGeneral` index; the C++ SR implementation does the
     same so the actual direct-class parameter values are retained rather than
     renormalizing the entire `F` vector after every update.

7. **Performance / fused local estimator**
   - The Heisenberg `local_fused()` strategy is now ported to TFIM.  For each
     distinct spatial image `y=gx`, the code constructs `M(y)` and the
     one-site-flipped-row matrix `Nm`, evaluates one Pfaffian/inverse, and forms
     `Z = M^{-1} Nm^T`.
   - Every nearest-neighbour `X_i X_j` configuration differs in two rows/columns
     only.  The ratio `Pf(M')/Pf(M)` is therefore evaluated with the same
     rank-4 Pfaffian-update algebra as in the Heisenberg implementation, rather
     than recomputing the full projected amplitude for every bond.
   - Because TFIM has no continuous `P_{S=0}` spin quadrature, this path is
     simpler than the Heisenberg version: there is one discrete spin state per
     spatial image and no spin-node loop.
   - A pivot-ratio threshold (`rcond_tol`, CLI `--rcond-tol`, default `1e-8`)
     selects a direct-Pfaffian fallback for ill-conditioned images.  The old
     exact projected-amplitude local estimator remains in the source as
     `local_energy_reference()` for validation.
   - The Metropolis proposal still calls the projected amplitude directly, just
     as in the Heisenberg sampler.  Thus the optimization accelerates the local
     Hamiltonian/SR measurement path, not the proposal ratio itself.
