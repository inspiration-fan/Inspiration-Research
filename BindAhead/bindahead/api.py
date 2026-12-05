"""Usability layer around byte-identical frozen compiler and runtime sources.

Validation establishes hashes, supported syntax, and explicit registration
structure. It does not prove that supplied dispatch values match an upstream
call. The original transformation rules are imported without modification.
"""
import copy
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = dict(generated='bindahead_provider_fused', producer='bindahead_provider_producer',
               consumer='bindahead_provider_consumer')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2)+'\n')

@lru_cache(maxsize=None)
def module(name):
    spec = importlib.util.spec_from_file_location('_bindahead_'+name, ROOT/'experiments'/f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def verify_sources():
    inventory = read(ROOT/'provenance/frozen-sources.json')
    for record in inventory['frozen_dependencies']:
        if sha(ROOT/record['path']) != record['sha256']:
            raise ValueError('Frozen dependency changed: '+record['path'])
    return dict(passed=True, dependencies=len(inventory['frozen_dependencies']),
                scope='Content identity, not numerical certification.')

def registration_path(registration):
    if str(registration) in ['silu', 'gelu_tanh']:
        return ROOT/'registrations'/f'{registration}.json'
    return Path(registration).resolve(strict=True)

def _load(registration):
    verify_sources()
    path = registration_path(registration)
    reg = read(path)
    # New artifact-layer usability checks, not part of the frozen pass.
    witnesses = reg.get('producer', {}).get('source_witnesses', [])
    for role in ['layout', 'producer_call', 'dispatch']:
        matching = [item for item in witnesses if item.get('role') == role]
        if not matching or any(not isinstance(item.get('fragments'), list) or
                not item['fragments'] or any(not isinstance(s, str) or not s.strip()
                                            for s in item['fragments']) for item in matching):
            raise ValueError('A nonempty source witness is required for '+role)
    core = module('compile_provider_fusion')
    sources, receipt = core.emit(reg)
    inventory = read(ROOT/'provenance/frozen-sources.json')
    matches = [name for name, item in inventory['registrations'].items()
               if sha(path) == item['registration_sha256']]
    known = matches[0] if matches else None
    if known:
        expected = inventory['registrations'][known]['emitted_source_sha256']
        actual = {role: hashlib.sha256(code.encode()).hexdigest() for role, code in sources.items()}
        if actual != expected:
            raise ValueError('Bundled registration failed byte-identical source replay')
    receipt.update(bundled_registration=known, registration_sha256=sha(path),
        qualification_status='prior-qualified-bundled-source' if known else 'unqualified-registration',
        semantic_validation=False,
        validation_scope='Pinned file hashes, supported syntax, dependency closure, fixed consumer form, and source-witness presence. Supplied template flags/scalars/layout remain trusted annotations; witness presence does not establish correspondence to those values.',
        wrapper_checks='Nonempty required witness roles; added for artifact usability, outside frozen optimization rules.')
    return reg, sources, receipt

def validate(registration='gelu_tanh'):
    _, sources, receipt = _load(registration)
    return dict(valid=True, **receipt,
                emitted_source_sha256={r:hashlib.sha256(s.encode()).hexdigest() for r,s in sources.items()})

def emit(registration, out):
    reg, sources, receipt = _load(registration)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for role, source in sources.items():
        (out/f'{role}.cu').write_text(source)
    receipt.update(schema='bindahead.portable-recipe.v1', compile_flags=module('compile_provider_fusion').FLAGS,
                   fan_in=reg['producer']['layout']['fan_in'], bound_facts={},
                   artifacts={r:dict(source=f'{r}.cu', source_sha256=sha(out/f'{r}.cu'), entry=ENTRIES[r])
                              for r in sources})
    write(out/'recipe.json', receipt)
    return receipt

def _recipe(path):
    path = Path(path).resolve(strict=True)
    result = read(path)
    if result.get('schema') != 'bindahead.portable-recipe.v1':
        raise ValueError('Expected a portable emitted recipe')
    if result['compile_flags'] != module('compile_provider_fusion').FLAGS:
        raise ValueError('Compile flags differ from the qualified policy')
    for artifact in result['artifacts'].values():
        source = (path.parent/artifact['source']).resolve(strict=True)
        if sha(source) != artifact['source_sha256']:
            raise ValueError('Emitted source hash changed')
    return path, result

def compile_recipe(recipe, out, nvcc='nvcc'):
    verify_sources()
    path, data = _recipe(recipe)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = copy.deepcopy(data)
    result.update(schema='bindahead.portable-build.v1', recipe_sha256=sha(path),
                  gpu_kernels_executed=False, toolchain=subprocess.check_output([nvcc,'--version'],text=True))
    for role, artifact in result['artifacts'].items():
        source, cubin = out/f'{role}.cu', out/f'{role}.cubin'
        source.write_bytes((path.parent/artifact['source']).read_bytes())
        command = [nvcc, *data['compile_flags'], str(source), '-o', str(cubin)]
        with (out/f'{role}.build.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        artifact.update(source=str(source), cubin=str(cubin), cubin_sha256=sha(cubin), command=command)
        write(out/'build.partial.json', result)
    result['completed'] = True
    write(out/'build.json', result)
    return result

def bind(recipe, rows, width, out, entry='bindahead_provider_static'):
    verify_sources()
    if type(rows) is not int or not 1 <= rows <= 512 or type(width) is not int or width <= 0 or width % 128:
        raise ValueError('Require 1 <= rows <= 512 and positive width divisible by 128')
    if not re.fullmatch(r'[A-Za-z_]\w*', entry):
        raise ValueError('Entry must be a C identifier')
    path, data = _recipe(recipe)
    if data['bound_facts']:
        raise ValueError('This recipe already has bound facts')
    binder = module('provider_binding')
    artifact = data['artifacts']['generated']
    source = (path.parent/artifact['source']).read_text()
    fragment = binder.kernel_fragment(source, artifact['entry'])
    original = 'extern "C" '+fragment
    if source.count(original) != 1:
        raise ValueError('Expected one exported generated entry')
    facts = dict(dim_x=width, dim_y=rows)
    replacement, binding = binder.emit(fragment, artifact['entry'], facts, entry=entry)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = copy.deepcopy(data)
    for role, record in result['artifacts'].items():
        text = source.replace(original,replacement) if role == 'generated' else (path.parent/record['source']).read_text()
        target = out/f'{role}.cu'
        target.write_text(text)
        record.update(source=target.name, source_sha256=sha(target))
        if role == 'generated':
            record['entry'] = entry
    result.update(bound_facts=facts, binding=binding, qualification_status='new-bound-artifact-requires-qualification')
    write(out/'recipe.json', result)
    return result

def build_adapter(build, out, width=10240, min_rows=1, max_rows=512,
                  manual_build=None, emit_only=False):
    verify_sources()
    build = Path(build).resolve(strict=True)
    data = read(build)
    if data.get('schema') != 'bindahead.portable-build.v1' or not data.get('completed'):
        raise ValueError('Expected a completed portable CUDA build')
    adapter = module('phase14_build_fusion_adapter')
    if data['bound_facts']:
        width = data['bound_facts']['dim_x']
        min_rows = max_rows = data['bound_facts']['dim_y']
    manual = read(manual_build) if manual_build else None
    if manual:
        required = ['source','source_sha256','cubin','cubin_sha256','entry','command']
        if not all(key in manual for key in required):
            raise ValueError('A manual build receipt requires source/CUBIN paths and hashes, entry, and exact build argv')
        for key in ['source','cubin']:
            path = (Path(manual_build).resolve().parent/manual[key]).resolve(strict=True)
            if sha(path) != manual[key+'_sha256']:
                raise ValueError('Manual artifact hash mismatch')
            manual[key] = str(path)
    contract = dict(producer_policy=data['producer_policy'], consumer_policy=data['explicit_consumer_policy'],
                    intermediate='BF16 with source-preserved typed rounding boundaries')
    contract_sha = hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    records = []
    for role in adapter.ROLES:
        original = data['artifacts']['generated' if role == 'manual' else role]
        record = {k:original[k] for k in ['source','source_sha256','cubin','cubin_sha256','entry','command']}
        record.update(id=role, role=role, abi=adapter.ABIS[role], numerical_contract_sha256=contract_sha)
        if role == 'manual' and manual:
            record.update({key:manual[key] for key in required})
        records.append(record)
    spec = dict(schema=adapter.SCHEMA, schedule=adapter.SCHEDULE, numerical_contract=contract,
        artifacts=records, variants=[dict(id='registered', k=width, fan_in=data['fan_in'],
            min_rows=min_rows,max_rows=max_rows,**{r:r for r in adapter.ROLES},
            bound_facts=data['bound_facts'], source_layout_evidence=data['layout_annotation'])],
        scope='Shared candidate adapter. Installed reference bypasses it. Runtime rejection requires caller fallback.',
        provenance=dict(manual_is_generated_alias=not bool(manual),
                        alias_scope='An alias only satisfies the frozen adapter ABI and is never exposed as an independent manual comparison.',
                        source_build_sha256=sha(build), qualification_status=data['qualification_status']))
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    input_path = out/'input.json'
    write(input_path,spec)
    command=[sys.executable,str(ROOT/'experiments/phase14_build_fusion_adapter.py'),
             '--manifest',str(input_path),'--out',str(out/'native')]
    if emit_only:
        command.append('--emit-only')
    subprocess.run(command,check=True)
    return dict(manifest=str(out/'native/manifest.json'), manual_is_generated_alias=not bool(manual),
                qualification_status='Run native whole-chain qualification before integration')
