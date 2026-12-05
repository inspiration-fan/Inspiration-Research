# BindAhead FP8 Reproduction

SiLU/GELU-tanh → group-128 FP8. Pinned registrations regenerate fused CUDA and the matched two-kernel materialized control; emitted SHA-256 hashes match the frozen sources.

## CPU · Python 3.10+

```sh
python -m bindahead check
python -m unittest discover -s tests -v
python -m bindahead emit --registration silu --out build/silu
python -m bindahead emit --registration gelu_tanh --out build/gelu
python -m bindahead bind --recipe build/gelu/recipe.json --rows 1 --width 10240 --out build/gelu-static
```

## GPU · H20 (SM90a)

NVCC 13.3.33 at `/usr/local/cuda`, PyTorch 2.14.0+cu130, Triton 3.8.0, vLLM 0.34.0, FlashInfer Python 0.7.3. Run after CPU emission:

```sh
python examples/check_environment.py --gpu
python -m bindahead compile --recipe build/gelu/recipe.json --out build/cubin
python examples/build_manual.py --out build/manual
python -m bindahead build-adapter --build build/cubin/build.json --manual-build build/manual/manual-build.json --out build/runtime
python examples/qualify.py --manifest build/runtime/native/manifest.json --out build/qualification.json
```

GELU qualification checks 12 cases against the installed native chain: FP8 output, padded scales, BF16 intermediate, input immutability and guard regions.

[Source revisions and checksums](provenance/frozen-sources.json) · [Third-party notices](licenses/)
