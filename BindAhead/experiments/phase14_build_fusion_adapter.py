#!/usr/bin/env python3
"""Build the common, arithmetic-free Phase14 candidate adapter.

The input is a declarative manifest linking frozen compiler outputs and the
independently built matched manual artifact. This builder does not select a
producer, transform its arithmetic, tune a schedule, or alter emitted CUDA.
Use --emit-only for a CPU-only source/manifest inspection without compilation.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'experiments/phase14_fusion_adapter.cpp.in'
SCHEMA = 'bindahead.phase14.fusion-adapter-input.v1'
ROLES = ('producer', 'consumer', 'manual', 'generated')
SCHEDULE = dict(block_threads=128, group_width=128, row_alignment=4,
                grid_sms_multiplier=8)
ABIS = {'producer': ['intermediate', 'input', 'int32_k', 'int32_m'],
        **{r: ['q', 'scale_backing', 'input', 'int32_k', 'int32_m']
           for r in ROLES[1:]}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_unique(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def identifier(value, label):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value):
        raise ValueError(f'{label} must be a plain identifier: {value!r}')
    return value


def checked_file(record, key, base):
    if key not in record or key + '_sha256' not in record:
        raise ValueError(f'Missing {key} path/hash')
    p = Path(record[key])
    if not p.is_absolute():
        p = base / p
    p = p.resolve(strict=True)
    digest = sha(p)
    if digest != record[key + '_sha256']:
        raise ValueError(f'Content hash mismatch: {p}')
    return str(p)


def load_input(path):
    path = Path(path).resolve(strict=True)
    data = json.loads(path.read_text())
    allowed_top = {'schema', 'artifacts', 'variants', 'schedule', 'numerical_contract',
                   'source_receipts', 'scope', 'provenance', 'freeze_receipt'}
    unknown = set(data) - allowed_top
    if unknown:
        raise ValueError(f'Unknown input fields: {sorted(unknown)}')
    if data.get('schema') != SCHEMA:
        raise ValueError(f'Expected schema {SCHEMA}')
    if data.get('schedule') != SCHEDULE:
        raise ValueError('Launch schedule must match the frozen block128/group128 mapping')
    if not isinstance(data.get('numerical_contract'), dict) or not data['numerical_contract']:
        raise ValueError('A nonempty numerical contract/provenance record is required')
    contract = json.dumps(data['numerical_contract'], sort_keys=True, separators=(',', ':'))
    contract_sha = hashlib.sha256(contract.encode()).hexdigest()
    artifacts = data.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError('Expected a nonempty artifact list')
    by_id = {}
    validated = []
    for index, artifact in enumerate(artifacts):
        permitted = {'id', 'role', 'source', 'source_sha256', 'cubin', 'cubin_sha256',
                     'entry', 'abi', 'command', 'numerical_contract_sha256',
                     'provenance', 'compiler_manifest', 'compiler_manifest_sha256'}
        if set(artifact) - permitted:
            raise ValueError(f'Unknown artifact fields: {sorted(set(artifact) - permitted)}')
        aid = identifier(artifact.get('id'), 'Artifact id')
        if aid in by_id:
            raise ValueError(f'Duplicate artifact id: {aid}')
        role = artifact.get('role')
        if role not in ROLES or artifact.get('abi') != ABIS[role]:
            raise ValueError(f'Unregistered role/ABI: {aid}')
        if artifact.get('numerical_contract_sha256') != contract_sha:
            raise ValueError(f'Artifact numerical-contract mismatch: {aid}')
        identifier(artifact.get('entry'), 'CUDA entry')
        record = dict(artifact)
        for key in ('source', 'cubin'):
            record[key] = checked_file(artifact, key, path.parent)
        if 'compiler_manifest' in artifact:
            record['compiler_manifest'] = checked_file(artifact, 'compiler_manifest', path.parent)
        command = artifact.get('command')
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ValueError(f'Artifact needs exact recorded build argv: {aid}')
        by_id[aid] = index
        validated.append(record)
    variants = data.get('variants')
    if not isinstance(variants, list) or not variants:
        raise ValueError('Expected nonempty variants')
    ids = set()
    domains = []
    validated_variants = []
    for variant in variants:
        allowed = {'id', 'k', 'fan_in', 'min_rows', 'max_rows', *ROLES,
                   'bound_facts', 'source_layout_evidence', 'provenance'}
        if set(variant) - allowed:
            raise ValueError(f'Unknown variant fields: {sorted(set(variant) - allowed)}')
        vid = identifier(variant.get('id'), 'Variant id')
        if vid in ids:
            raise ValueError(f'Duplicate variant id: {vid}')
        ids.add(vid)
        for key in ('k', 'fan_in', 'min_rows', 'max_rows'):
            if type(variant.get(key)) is not int or variant[key] <= 0:
                raise ValueError(f'{vid}: {key} must be a positive integer')
        k, fan_in, low, high = (variant[key] for key in ('k', 'fan_in', 'min_rows', 'max_rows'))
        if k % 128 or k > (1 << 31) - 1 or fan_in * k > (1 << 31) - 1:
            raise ValueError(f'{vid}: invalid packed/ABI width')
        if low > high or high > 512 or high * (k // 128) + 65536 >= 1 << 32:
            raise ValueError(f'{vid}: rows/indexing outside frozen consumer domain')
        for old_k, old_fan, old_low, old_high in domains:
            if k == old_k and fan_in == old_fan and max(low, old_low) <= min(high, old_high):
                raise ValueError(f'Overlapping variant domain: {vid}')
        domains.append((k, fan_in, low, high))
        record = dict(variant)
        for role in ROLES:
            aid = variant.get(role)
            if aid not in by_id or validated[by_id[aid]]['role'] != role:
                raise ValueError(f'{vid}: invalid {role} artifact link')
            record[role + '_index'] = by_id[aid]
        if not isinstance(variant.get('bound_facts'), dict):
            raise ValueError(f'{vid}: bound facts must be explicit, including an empty object')
        if not isinstance(variant.get('source_layout_evidence'), dict) or not variant['source_layout_evidence']:
            raise ValueError(f'{vid}: installed source-layout evidence is required')
        validated_variants.append(record)
    receipts = []
    for receipt in data.get('source_receipts', []):
        p = checked_file(receipt, 'path', path.parent)
        receipts.append(dict(receipt, path=p))
    return dict(data, artifacts=validated, variants=validated_variants,
                source_receipts=receipts, input_manifest=str(path),
                input_manifest_sha256=sha(path), numerical_contract_sha256=contract_sha)


def emit(data):
    tables = ['static const Artifact artifacts[] = {']
    for a in data['artifacts']:
        tables.append('  {' + json.dumps(a['cubin']) + ', ' + json.dumps(a['entry']) + '},')
    tables.append('};\nstatic const Variant variants[] = {')
    for v in data['variants']:
        values = [json.dumps(v['id']), *(str(v[k]) for k in ('k', 'fan_in', 'min_rows', 'max_rows')),
                  *(str(v[r + '_index']) for r in ROLES)]
        tables.append('  {' + ', '.join(values) + '},')
    tables.append('};')
    tables.append('static const char* input_manifest_sha256 = ' +
                  json.dumps(data['input_manifest_sha256']) + ';')
    template = TEMPLATE.read_text()
    if template.count('@TABLES@') != 1:
        raise ValueError('Unexpected adapter template')
    return template.replace('@TABLES@', '\n'.join(tables))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--emit-only', action='store_true')
    args = p.parse_args()
    data = load_input(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    source = args.out / 'adapter.cpp'
    with source.open('x') as f:
        f.write(emit(data))
    flags = ['-O3', '-std=c++20']
    includes = ['/usr/local/cuda/include']
    link_flags = ['-L/usr/local/cuda/lib64/stubs', '-lcuda']
    record = dict(schema='bindahead.phase14.fusion-adapter-build.v1',
                  input=data, source=str(source.resolve()), source_sha256=sha(source),
                  template_sha256=sha(TEMPLATE), builder_sha256=sha(__file__),
                  extra_cflags=flags, extra_include_paths=includes, extra_ldflags=link_flags,
                  torch_cuda_arch_list='9.0a',
                  emit_only=args.emit_only, operator='bindahead_fusion14::run',
                  diagnostic_operator='bindahead_fusion14::run_mode',
                  prepare_operator='bindahead_fusion14::prepare',
                  scope='Arithmetic-free common candidate adapter; original installed chain bypasses it. '
                        'Materialized launches matched producer then consumer; manual/generated each '
                        'launch one fused kernel. Identical preallocated intermediate is passed to all.',
                  fallback='Unsupported contexts are rejected here; integration must call the original '
                           'whole chain before invoking this op. No recursive monkeypatch fallback.')
    if not args.emit_only:
        # The build target is frozen; do not ask an available GPU to choose it.
        os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
        from torch.utils.cpp_extension import load
        build = args.out / 'build'
        build.mkdir()
        os.environ.setdefault('MAX_JOBS', '2')
        library = load(name='bindahead_fusion14_native', sources=[str(source.resolve())],
                       extra_cflags=flags, extra_include_paths=includes,
                       extra_ldflags=link_flags, build_directory=str(build.resolve()),
                       is_python_module=False, with_cuda=True, verbose=True)
        record.update(library=str(Path(library).resolve()), library_sha256=sha(library))
    write_unique(args.out / 'manifest.json', record)
    print(json.dumps(dict(out=str(args.out), emit_only=args.emit_only,
                          variants=len(data['variants']), artifacts=len(data['artifacts']),
                          source_sha256=record['source_sha256'])))


if __name__ == '__main__':
    main()
