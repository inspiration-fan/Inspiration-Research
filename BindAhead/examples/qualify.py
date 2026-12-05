"""Small native whole-chain check, not a performance or exhaustive-domain test."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bindahead.runtime import Provider

def exact(a,b):
    import torch
    return torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True)
    p.add_argument('--registration',choices=['silu','gelu_tanh'],default='gelu_tanh')
    p.add_argument('--rows',type=int,nargs='+',default=[1,4,16])
    p.add_argument('--width',type=int,default=10240)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    out=Path(args.out)
    if out.exists():
        raise ValueError('Output must be new')
    import torch
    import vllm._custom_ops
    from flashinfer.gemm.gemm_base import get_fp8_blockscale_gemm_runner_sm90
    torch.manual_seed(20261203)
    provider=Provider(args.manifest)
    quantizer=get_fp8_blockscale_gemm_runner_sm90()
    activation=getattr(torch.ops._C, 'silu_and_mul' if args.registration=='silu' else 'gelu_tanh_and_mul')
    records=[]
    for m in args.rows:
        k=args.width
        for pattern in ['normal','zero','finite_bits','raw_bits']:
            if pattern=='normal':
                x=torch.randn(m,2*k,device='cuda',dtype=torch.bfloat16)
            elif pattern=='zero':
                x=torch.zeros(m,2*k,device='cuda',dtype=torch.bfloat16)
            else:
                bits=(torch.arange(m*2*k,device='cuda',dtype=torch.int64)*40503+8191)%65536
                if pattern=='finite_bits':
                    bits=torch.where((bits&32640)==32640,bits&32768,bits)
                x=bits.to(torch.int16).view(torch.bfloat16).reshape(m,2*k)
            input_before=x.clone()
            allocations=[]
            def guarded(shape,dtype):
                count=1
                for dim in shape:count*=dim
                base=torch.full((count+128,),13,device='cuda',dtype=dtype)
                before=base.clone();allocations.append((base,before))
                return base[64:-64].view(shape)
            mid=guarded((m,k),torch.bfloat16)
            q=guarded((m,k),torch.uint8).view(torch.float8_e4m3fn)
            scale=guarded((k//128,((m+3)//4)*4),torch.float32)
            activation_ref=torch.empty_like(mid)
            provider.prepare(x)
            modes=['installed','materialized','generated']+(['manual'] if provider.manual_available else [])
            states={};guards={};intermediate_exact=None
            for mode in modes:
                for base,before in allocations:base.copy_(before)
                if mode=='installed':
                    activation(activation_ref,x)
                    quantizer.fp8_quantize_1x128(activation_ref,q,scale,False)
                else:
                    provider.run(x,mid,q,scale,mode)
                torch.cuda.synchronize()
                states[mode]=(q.clone(),scale.clone())
                guards[mode]=all(exact(a[:64],b[:64]) and exact(a[-64:],b[-64:]) for a,b in allocations) and exact(x,input_before)
                if mode=='materialized':intermediate_exact=exact(mid,activation_ref)
            record=dict(rows=m,width=k,pattern=pattern,guards=guards,
                        intermediate_exact=intermediate_exact,
                        outputs={mode:dict(q_exact=exact(state[0],states['installed'][0]),
                                          complete_scale_backing_exact=exact(state[1],states['installed'][1]))
                                 for mode,state in states.items()})
            records.append(record)
    passed=all(all(r['guards'].values()) and r['intermediate_exact'] and
               all(all(v.values()) for v in r['outputs'].values()) for r in records)
    result=dict(schema='bindahead.portable-qualification.v1',passed=passed,
                manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                seed=20261203,device=str(torch.cuda.get_device_properties(0)),torch_version=torch.__version__,
                performance_samples_collected=False,
                scope='Finite selected whole-chain inputs, complete scale backing, intermediate and guards; not exhaustive fusion or model quality equivalence.',
                cases=records)
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,cases=len(records))))
    if not passed:raise SystemExit(1)

if __name__=='__main__':main()
