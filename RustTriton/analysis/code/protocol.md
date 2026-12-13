# Gate substitution experiment

## Partition of the inputs

Development uses the 24 shape and topology pairs in sweep.rs. Fit the three-entry palette and one-entry anchor only on the first 12 forward observations of ReGLU in these 24 pairs. Fit by minimizing the geometric mean of the best within-palette latency relative to the six-by-six minimum. Break ties by worst regret then lexicographic order. A fixed tile is the best one-entry palette.

The independent evaluation crosses M in {32,128,384} with (K,H,P) in {(256,1024,256),(1024,256,1024),(192,768,384),(511,257,513)} and chain or fork. Fork outputs H columns. Retain all tails. Use ReGLU, SwiGLU and tanh GeGLU with forward seed 17 and reverse seed 903. Keep the same builds, grid and arithmetic. Neither palette fitting nor selection reads confirmation times.

## Policies

Compare the six diagonal graph candidates, an unrestricted 36-pair search, the single global anchor, all nine retained pairs, a five-plan cross followed by at most one recombination measurement, and reuse of the ReGLU choice for both other gates after fresh code generation and validation. Axis probes keep the other projection at the anchor. Select the fastest observed plan after measuring a new proposed pair. A pinned first axis permits only variation on the other. Use the first 12 samples per plan to select and the remaining 24 to confirm. Repeat with alternate seed and reverse order. Use the H20 Rust surface for policy replay, timed Python Triton per-product autotuning and TorchInductor as external controls. Separately test the deployable policy with fresh, on-demand Rust compilation.

The primary comparison is confirmed geometric mean latency relative to the 36-proposal selector. Report the structure-level distribution, paired shape bootstrap sensitivity, and separately count trials and wall time. Compare paired latency by averaging log ratios over both orders, three gates and two topologies within each of the twelve shape tuples. Preserve changes of ranking and compare to the single anchor and the topologies separately.
