# When covariance moves parameters without changing predictions

This repository contains a new audit of the five-input benchmark and paired experiments on covariance adaptation. The [earlier study](https://doi.org/10.5281/zenodo.19489234) reported a large coefficient share as evidence of irreversible loss of feasibility. The stored records do not support that inference. Use the new results below for the measurement and displacement questions. The [historical code and materials](https://github.com/crabsatellite/barrier-aware-search/tree/724ea08d7b81aa1aa70497f579d64a2efdb768f1) remain available.

## Results and their limits

- An [exhaustive orbit check](src/orbit_audit.cpp) covers all 4,294,967,296 tables without overlap. With the complete representative median, an orbit-invariant decision has density at least 0.44914. The historical fixed subsample has a different sharp lower bound, about 0.007304. Neither bound describes every fitted non-invariant score.
- A [matched reconstruction](src/matched_median.py) recovers all 90 archived density counts using the historical subsample. With the archived matrices 57 pass the density check. Applying the same feature function on both sides gives zero at those frozen parameters. The [complete-median comparison](src/fixed_audit.py) gives 44 and zero. These counts are for one constraint only. See also the [column-scale controls](src/column8.py).
- In [eight paired panels](src/paired.py), retaining cross-covariance increased the terminal squared projection of the mean onto redundant directions. With the full penalty the difference is primarily [alignment with the starting mean](src/displacement.py). None of the [fork means](src/fork_check.py) qualified as a feasible recovery start. No irreversibility claim follows.
- [Design fixed before the new panel runs](experiments/paired-design.md), [paired results](data/paired-summary.json), [traces](data/trajectories.json.gz), [follow-up calculation](src/followup.py), [follow-up results](data/followup.json), [local algebra checks](src/TransportChecks.lean). The follow-up and displacement analysis were added after the primary run.

## Reproduction

Use a little-endian Linux host, Python 3.11, NumPy 1.24.2, OpenBLAS and a C++17 compiler named `g++`. Keep Python assertions enabled. The CPU path does not require torch or a GPU. The four input files are already included. [audit_core.py](src/audit_core.py) verifies their SHA-256 hashes before loading them and uses the original CPU feature and optimizer routines. Run at the repository root.

```sh
python3 -B src/verify_revision.py
python3 -B src/verify_revision.py --rebuild
```

The first command checks report counts and consistency. The second rebuilds the outputs in temporary storage. It includes a 512 MiB orbit bitset and up to six single-threaded workers. For bit-level comparisons of the nine reports on matching platforms use `--strict` instead of `--rebuild`. Linear algebra and compression libraries can affect exact outputs. Tests apply to the reconstructed benchmark. They do not certify the original response labels or the interpretation of a heuristic constraint as a complexity-theoretic barrier.

## Local proof checks

Use Lean 4.30.0-rc2 with [Mathlib at defda893](https://github.com/leanprover-community/mathlib4/tree/defda893c008015592dbbf4e7d7c00a58aa62745). Inside a Lake environment providing that revision, run `lake env lean --trust=0 /absolute/path/to/src/TransportChecks.lean`. The final queries print the axiom dependencies of the named lemmas. These checks cover specific mathematical steps. They do not formalize the whole paper or certify the experimental programs.

## License

The code is available under the [MIT license](LICENSE).
