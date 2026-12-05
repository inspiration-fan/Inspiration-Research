"""Restricted same-ABI wrapper generation for source-available CUDA providers.

This automates binding, not semantic fact discovery. The caller supplies a
provider registration and validated integer facts. Kernel arithmetic is not
rewritten: an inlined device body receives literals from an ABI-compatible
wrapper. There is no claim that this compiler primitive is novel.
"""
import hashlib,re

def uncomment(source,reject_literals=True):
    # Keep byte positions for source receipts. Reject literals in the fragment:
    # the current provider kernels have none outside comments.
    def replace(match):
        if reject_literals and match[0][0] in ['"',"'"]:raise ValueError('string/character literals require a full C++ parser')
        return ''.join('\n' if c=='\n' else ' ' for c in match[0])
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*',replace,source,flags=re.S)

def kernel_fragment(source,name):
    clean=uncomment(source,reject_literals=False)
    pattern=r'__global__\s+void\s+'+re.escape(name)+r'\s*\('
    matches=list(re.finditer(pattern,clean))
    if len(matches)!=1:raise ValueError('expected one explicit global definition')
    start=matches[0].start();opening=clean.find('{',matches[0].end());depth=0
    for end in range(opening,len(clean)):
        if clean[end]=='{':depth+=1
        elif clean[end]=='}':
            depth-=1
            if depth==0:return source[start:end+1]
    raise ValueError('unterminated kernel')

def emit(fragment,name,bindings,entry='bindahead_provider'):
    clean=uncomment(fragment)
    if any(t in clean for t in ['<<<','__launch_bounds__','cooperative_groups','asm(']):
        raise ValueError('unsupported launch or execution contract')
    match=re.match(r'__global__\s+void\s+'+re.escape(name)+r'\s*\((.*?)\)\s*\{',clean,re.S)
    if not match:raise ValueError('unsupported kernel signature')
    params=[]
    for declaration in match[1].split(','):
        declaration=declaration.strip()
        declaration=re.sub(r'\s*=\s*0\s*$','',declaration)
        p=re.fullmatch(r'(.+?\s|.+?\*)([A-Za-z_]\w*)',declaration)
        if not p:raise ValueError('unsupported parameter '+declaration)
        params.append(dict(type=p[1].strip(),name=p[2],declaration=declaration))
    names=[p['name'] for p in params]
    if len(set(names))!=len(names) or not set(bindings)<=set(names):raise ValueError('ambiguous/unknown parameter')
    arguments=[];facts=[]
    for index,p in enumerate(params):
        if p['name'] not in bindings:arguments.append(p['name']);continue
        value=bindings[p['name']]
        ctype=p['type'].removeprefix('const ').strip()
        if ctype not in ['int','int64_t','uint32_t','uint64_t']:raise ValueError('integer scalar facts only')
        bits=64 if '64' in ctype else 32;signed=not ctype.startswith('u')
        low=-(1<<(bits-1)) if signed else 0;high=(1<<(bits-int(signed)))-1
        if type(value)!=int or not low<=value<=high:raise ValueError('out-of-range fact')
        literal=f'{value}{"LL" if signed else "ULL"}' if value!=-2**63 else '(-9223372036854775807LL-1LL)'
        arguments.append(f'static_cast<{ctype}>({literal})')
        facts.append(dict(index=index,name=p['name'],type=ctype,value=value))
    bodyname=name+'_bindahead_body'
    device=re.sub(r'__global__\s+void\s+'+re.escape(name)+r'\b','__device__ __forceinline__ void '+bodyname,fragment,count=1)
    wrapper='extern "C" __global__ void '+entry+'('+', '.join(p['declaration'] for p in params)+') {\n'+bodyname+'('+', '.join(arguments)+');\n}\n'
    return device+'\n'+wrapper,dict(entry=entry,parameters=params,facts=facts,body_sha256=hashlib.sha256(fragment.encode()).hexdigest(),
        boundary='explicit kernel registration and fact specification; unchanged arithmetic body; no automatic invariant discovery')

def guard(receipt,values):
    return all(values[f['name']]==f['value'] for f in receipt['facts'])
