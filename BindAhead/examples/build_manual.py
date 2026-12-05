"""Compile the retained independent CUDA comparison; no GPU kernels run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bindahead import api

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True);p.add_argument('--nvcc',default='nvcc');args=p.parse_args()
    api.verify_sources()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    source=out/'manual.cu';source.write_bytes((api.ROOT/'examples/manual.cu').read_bytes())
    cubin=out/'manual.cubin'
    command=[args.nvcc,*api.module('compile_provider_fusion').FLAGS,str(source),'-o',str(cubin)]
    with (out/'build.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    record=dict(source=str(source),source_sha256=api.sha(source),cubin=str(cubin),cubin_sha256=api.sha(cubin),
                entry='bindahead_manual_gelu_quant',command=command,
                gpu_kernels_executed=False,role='retained independent CUDA comparison',
                scope='Existing manually composed numerical implementation, not a generated alias and not an engineer-effort measurement.')
    api.write(out/'manual-build.json',record)
    print(json.dumps(dict(receipt=str(out/'manual-build.json'),gpu_kernels_executed=False)))

if __name__=='__main__':main()
