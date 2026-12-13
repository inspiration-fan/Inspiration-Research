# RustTriton: Progressive GPU Programming with Automatic Schedule Generation

Experiment harnesses, raw NVIDIA H20 event samples, and CPU scripts that rebuild the paper’s statistics and six figures. Run from this directory.

## Recompute the results on a CPU

The original analysis used Python 3.11, NumPy 2.0.0, and Matplotlib 3.10.9. Keep assertions enabled.

```sh
(cd analysis && sha256sum -c SHA256SUMS)
python3 analysis/reproduce.py > results.txt
diff -u analysis/expected.txt results.txt
python3 analysis/figures.py
```

`SHA256SUMS` records digests for all inputs and harness sources. Both panel summaries and the auxiliary broadcast table are regenerated as CSV files. The six vector figures are created in `figures/`. The script checks complete grids, trial counts, positive timestamps, scratch limits, the retained set and gate transfer. A summary line for a ratio gives its geometric mean, bootstrap endpoints, median, 90th percentile, maximum and the count below one over twelve shape tuples. Numeric code 0 denotes a chain and 1 a fork. Gates 0, 1 and 2 are ReGLU, SwiGLU and GeGLU.

## Evidence map

- `records/a0.csv` and `a1.csv` contain seven SDK policy runs per development case, including the selected launch sequence. `expr` leaves both products open. `local` pins the first. `expert` and `both` apply those choices with an explicit gate. `grid` uses a static shortlist. `seed` and `fixed` request one schedule. The harness checks constraints and independent FP64 results before reporting timings.
- `forward.csv` and `reverse.csv` are the complete development surfaces. `h0.csv` and `h1.csv` are the corresponding held-out surfaces. Each row records 36 samples in nanoseconds per eight calls. Selection reads the first 12. Confirmation reads the last 24. The `full` baseline selects from all 36 pairs in the search window. `oracle` is a hindsight minimum. `cross` is the verified proposal. The transfer column is named `both` in test.csv and `carry` in development.csv.
- `external.csv` and `heldexternal.csv` contain the Python Triton and TorchInductor controls for both seeds. A Python tuning key covers one product shape. A Rust search step covers a whole graph. A value of -1 marks an internal framework decision whose candidate count was not instrumented.
- `live0.csv` and `live1.csv` record actual proposal sequences and independent execution of the selected programs. An entry like `10:300000` encodes schedule pair (1,0) followed by the sum of the two middle event samples in nanoseconds. Divide by 16 for the median time per call in nanoseconds. The ReGLU search precedes both replacements within each shape and topology. The reverse pass reverses shape and topology groups.
- `code/protocol.md` records the separation of calibration and evaluation. The fixed list of six calibrated pairs is an additional post-hoc comparator. The primary cross policy uses the same frozen palette throughout.
- The eight JSON files are separate, previously collected H20 measurements. `support.py` reproduces the fusion proposal comparison and the framework-level model check. Their timing conventions differ from the two-projection study.

## Collect new measurements on an NVIDIA GPU

The gated-block experiments require the RustTriton 0.1.0 Linux SDK, stable Rust, a CUDA assembler, and an idle NVIDIA GPU. CPU replay does not require the SDK or CUDA. For the Python controls the original environment used PyTorch 2.11.0+cu130 and Triton 3.6.0. Use a fresh working directory. Preserve the supplied records for comparison.

```sh
source /path/to/RustTriton-SDK/activate
src="$PWD/analysis/code"
mkdir run
cd run
mkdir sweep-cache auto-cache-0 auto-cache-1 live-cache-0 live-cache-1
cp "$src/palette.txt" .
for bin in auto sweep live
do
  rt-rustc --cuda "$src/$bin.rs" -o "$bin" -O
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./sweep 0 > forward.csv
./sweep 1 > reverse.csv
python3 "$src/controls.py" > external.csv
./auto 0 > a0.csv
./auto 1 > a1.csv
HOLDOUT=1 ./sweep 0 > h0.csv
HOLDOUT=1 ./sweep 1 > h1.csv
python3 "$src/controls.py" --holdout > heldexternal.csv
./live 0 > live0.csv
./live 1 > live1.csv
```

The general search in `auto.rs` uses the released compiler directly. The calibration and bounded search are research implementations in the companion. `sweep.rs` and `live.rs` use the same public graph and stage APIs. The latter constructs only queried plans. The application may change its gate without retuning both products. New data should be analyzed in a copy with a new input manifest. The paper's frozen H20 palette is the anchor followed by the other retained indices in `palette.txt`.
