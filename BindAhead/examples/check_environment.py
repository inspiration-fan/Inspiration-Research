"""Inspect required versions without installing or modifying the environment."""
import argparse
import importlib.metadata
import json
import subprocess

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',action='store_true');args=p.parse_args()
    expected={'torch':'2.14.0+cu130','triton':'3.8.0','vllm':'0.34.0','flashinfer-python':'0.7.3'}
    observed={}
    for name in expected:
        try:observed[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:observed[name]=None
    distribution_versions=dict(observed)
    # Torch's installed distribution metadata may omit the CUDA local-version
    # suffix. Compare the runtime build identity used by the experiments.
    try:
        import torch
        observed['torch']=torch.__version__
    except ImportError:
        observed['torch']=None
    try:nvcc=subprocess.check_output(['nvcc','--version'],text=True)
    except FileNotFoundError:nvcc='not found'
    result=dict(expected=expected,observed=observed,distribution_versions=distribution_versions,nvcc=nvcc,
                matched=all(observed[k]==v for k,v in expected.items()) and 'V13.3.33' in nvcc)
    if args.gpu:
        import torch
        device=torch.cuda.get_device_properties(0)
        result['device']=dict(name=device.name,capability=[device.major,device.minor])
        result['matched']=result['matched'] and (device.major,device.minor)==(9,0)
    print(json.dumps(result,indent=2))
    if not result['matched']:raise SystemExit(1)

if __name__=='__main__':main()
