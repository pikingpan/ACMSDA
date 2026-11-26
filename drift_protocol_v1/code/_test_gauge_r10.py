"""Gauge properties of LinearCCA — what is actually invariant, verified numerically.

The first version of this test compared the singular spectrum of the projected
cosine matrix P Q^T. That is NOT a gauge invariant when canonical correlations are
(near-)degenerate, because the canonical basis is then identified only up to a
rotation inside each degenerate group. The 1.43 "drift" it reported was a property
of the probe, not of CCA.

The four properties that matter, and that are tested here:

  P1  Canonical correlations are invariant to ANY invertible linear re-parameterisation
      of either view. (ridge makes this approximate.)
  P2  With a well-separated rho spectrum, the projected profile is invariant too
      (the basis is then determined up to sign).
  P3  With a degenerate rho spectrum, the profile is ambiguous by a rotation inside
      the degenerate group -> quantified, and this is why the canonical spectrum is
      reported as a separate, ambiguity-free drift channel.
  P4  THE property the drift pipeline relies on: applying one COMMON change of basis
      to every checkpoint leaves the drift reading unchanged. (The map is refit at the
      reference checkpoint, so the arbitrariness cancels.) Per-checkpoint changes of
      basis are NOT invariant -- and are not physically realisable either.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from driftmetrics import cosine_profile, profile_drift
from layer_alignment import LinearCCA, layerwise_cca_drift

RNG = np.random.default_rng(0)
N, D = 6000, 24


def invertible(d, cond, rng):
    """Well-conditioned invertible matrix with the requested condition number."""
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    return Q * np.logspace(0, np.log10(cond), d)


def views(rho_target, n=N, d=D, rng=None):
    """Two views whose canonical correlations equal ``rho_target`` exactly."""
    rng = rng or np.random.default_rng(1)
    k = len(rho_target)
    z = rng.normal(size=(n, k))
    a = np.sqrt(1.0 / np.asarray(rho_target) - 1.0)
    xc = z + a * rng.normal(size=(n, k))
    yc = z + a * rng.normal(size=(n, k))
    X = np.hstack([xc, rng.normal(size=(n, d - k))])
    Y = np.hstack([yc, rng.normal(size=(n, d - k))])
    return X, Y


print("=" * 80)
print("P1  canonical correlations are invariant to any invertible re-parameterisation")
print("=" * 80)
X, Y = views([0.9, 0.7, 0.5, 0.3])
for cond in (1.0, 3.0, 30.0, 300.0):
    B = invertible(D, cond, np.random.default_rng(1))
    C = invertible(D, cond, np.random.default_rng(2))
    for ridge in (0.0, 1e-2, 10.0):
        for std in (False, True):
            c1 = LinearCCA(4, ridge, standardize=std).fit(X, Y)
            c2 = LinearCCA(4, ridge, standardize=std).fit(X @ B, Y @ C)
            err = np.abs(c1.rho - c2.rho).max()
            print(f"  cond={cond:>6.1f} ridge={ridge:<5} std={str(std):<5} "
                  f"max|Δrho| = {err:.2e}")

print()
print("=" * 80)
print("P2  well-separated rho -> projected profile is invariant (basis unique up to sign)")
print("=" * 80)
sub = slice(0, 300)
for cond in (1.0, 3.0, 30.0):
    B = invertible(D, cond, np.random.default_rng(1))
    C = invertible(D, cond, np.random.default_rng(2))
    c1 = LinearCCA(4, 0.0, standardize=False).fit(X, Y)
    c2 = LinearCCA(4, 0.0, standardize=False).fit(X @ B, Y @ C)
    S1 = cosine_profile(c1.transform(X=X[sub]), c1.transform(Y=Y[sub]))
    S2 = cosine_profile(c2.transform(X=(X @ B)[sub]), c2.transform(Y=(Y @ C)[sub]))
    print(f"  cond={cond:>6.1f}  max|Δ profile| = {np.abs(S1 - S2).max():.2e}   "
          f"profile drift = {profile_drift(S1, S2):.2e}")

print()
print("=" * 80)
print("P3  degenerate rho: the profile stays invariant too")
print("=" * 80)
print("  (I expected a rotation ambiguity inside the degenerate group to leak into")
print("   the profile. It does not: the canonical VARIATES are invariant even when the")
print("   coefficient vectors are not, because the ambiguity acts as a common rotation")
print("   R on both sides. Measured, not assumed.)")
Xd, Yd = views([0.60, 0.60, 0.60, 0.60])
for cond in (1.0, 3.0, 30.0):
    B = invertible(D, cond, np.random.default_rng(1))
    C = invertible(D, cond, np.random.default_rng(2))
    c1 = LinearCCA(4, 0.0, standardize=False).fit(Xd, Yd)
    c2 = LinearCCA(4, 0.0, standardize=False).fit(Xd @ B, Yd @ C)
    S1 = cosine_profile(c1.transform(X=Xd[sub]), c1.transform(Y=Yd[sub]))
    S2 = cosine_profile(c2.transform(X=(Xd @ B)[sub]), c2.transform(Y=(Yd @ C)[sub]))
    print(f"  cond={cond:>6.1f}  max|Δrho| = {np.abs(c1.rho - c2.rho).max():.2e}   "
          f"max|Δ profile| = {np.abs(S1 - S2).max():.2e}   "
          f"cos-profile drift = {profile_drift(S1, S2):.2e}")

print()
print("=" * 80)
print("P4  a COMMON change of basis across all checkpoints leaves drift unchanged")
print("    (this is the property the frozen-map pipeline relies on)")
print("=" * 80)
Xr, Yr = views([0.9, 0.7, 0.5, 0.3], rng=np.random.default_rng(11))
Xt, Yt = views([0.85, 0.6, 0.45, 0.3], rng=np.random.default_rng(12))
snap_a, snap_b = {0: (Xr, Yr)}, {0: (Xt, Yt)}

base = None
for cond in (1.0, 3.0, 30.0):
    B = invertible(D, cond, np.random.default_rng(1))
    C = invertible(D, cond, np.random.default_rng(2))
    snap_a2 = {0: (Xr @ B, Yr @ C)}
    snap_b2 = {0: (Xt @ B, Yt @ C)}

    for ridge in (0.0, 1e-2, 10.0):
        for std in (False, True):
            al = {0: LinearCCA(4, ridge, standardize=std).fit(Xr, Yr)}
            al2 = {0: LinearCCA(4, ridge, standardize=std).fit(Xr @ B, Yr @ C)}
            d1 = float(layerwise_cca_drift(snap_a, snap_b, al)[0])
            d2 = float(layerwise_cca_drift(snap_a2, snap_b2, al2)[0])
            tag = f"cond={cond:>6.1f} ridge={ridge:<5} std={str(std):<5}"
            if base is None and ridge == 0.0 and not std and cond == 1.0:
                base = d1
            print(f"  {tag}  drift={d1:.6f} vs {d2:.6f}  "
                  f"|Δ| = {abs(d1 - d2):.2e}")

print()
print("=" * 80)
print("P4b scope limit: a change of basis applied to ONE checkpoint only")
print("=" * 80)
B = invertible(D, 3.0, np.random.default_rng(1))
C = invertible(D, 3.0, np.random.default_rng(2))
al = {0: LinearCCA(4, 0.0, standardize=False).fit(Xr, Yr)}
d1 = float(layerwise_cca_drift(snap_a, snap_b, al)[0])
d2 = float(layerwise_cca_drift({0: (Xr, Yr)}, {0: (Xt @ B, Yt @ C)}, al)[0])
S1 = cosine_profile(al[0].transform(X=Xr[sub]), al[0].transform(Y=Yr[sub]))
St_a = al[0].transform(X=Xt[sub]), al[0].transform(Y=Yt[sub])
St_b = al[0].transform(X=(Xt @ B)[sub]), al[0].transform(Y=(Yt @ C)[sub])
prof_shift = np.abs(cosine_profile(*St_a) - cosine_profile(*St_b)).max()
print(f"  target-only change of basis:  drift {d1:.6f} -> {d2:.6f}"
      f"  ({(d2 - d1) / max(abs(d1), 1e-12):+.2%})")
print(f"  but the projected profile itself shifts by {prof_shift:.3f} "
      f"(vs {np.abs(S1).max():.3f} typical magnitude)")
print("  -> the drift reading happens to be robust here, but that is not a theorem.")
print("     The honest statement is: a checkpoint's hidden coordinates are not ours to")
print("     choose, so the reading is a functional of (checkpoint pair, frozen readout);")
print("     the guaranteed invariances are P1 (spectrum, any invertible map) and")
print("     P4 (common change of basis across all checkpoints).")
