"""Command line entry point; CPU actions do not import Torch or use CUDA."""
import argparse
import json
from . import api

def main():
    parser=argparse.ArgumentParser(description='Registered native-provider composition with frozen transformation rules')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('check',help='Verify frozen source identities')
    p=commands.add_parser('validate',help='Check hashes, syntax and witnesses; not semantic certification')
    p.add_argument('--registration',default='gelu_tanh')
    p=commands.add_parser('emit',help='Emit fused and materialized CUDA without a GPU')
    p.add_argument('--registration',default='gelu_tanh');p.add_argument('--out',required=True)
    p=commands.add_parser('compile',help='Compile emitted sources with NVCC; no GPU kernels run')
    p.add_argument('--recipe',required=True);p.add_argument('--out',required=True);p.add_argument('--nvcc',default='nvcc')
    p=commands.add_parser('bind',help='Apply the existing integer binder with explicit runtime guard facts')
    p.add_argument('--recipe',required=True);p.add_argument('--rows',type=int,required=True)
    p.add_argument('--width',type=int,required=True);p.add_argument('--out',required=True)
    p.add_argument('--entry',default='bindahead_provider_static')
    p=commands.add_parser('build-adapter',help='Build the shared arithmetic-free PyTorch adapter')
    p.add_argument('--build',required=True);p.add_argument('--out',required=True)
    p.add_argument('--width',type=int,default=10240);p.add_argument('--min-rows',type=int,default=1)
    p.add_argument('--max-rows',type=int,default=512)
    p.add_argument('--manual-build',help='Optional independent manual source/CUBIN build receipt')
    p.add_argument('--emit-only',action='store_true')
    args=vars(parser.parse_args());command=args.pop('command')
    function={'check':api.verify_sources,'compile':api.compile_recipe,'build-adapter':api.build_adapter}.get(command)
    function=function or getattr(api,command)
    result=function(**args)
    # Full transformation provenance is in the recipe; keep shell output short.
    if command in ['validate','emit','bind']:
        result={k:result[k] for k in ['valid','qualification_status','semantic_validation','bundled_registration','bound_facts'] if k in result}
    elif command=='compile':
        result={k:result[k] for k in ['completed','gpu_kernels_executed','qualification_status']}
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
