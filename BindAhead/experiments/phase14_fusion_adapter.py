"""Load the verified, target-independent Phase14 native fusion adapter.

This module installs no model hooks. The caller owns the observed serving-chain
replacement and calls the original path directly for ineligible contexts.
"""
import hashlib
import json
from pathlib import Path

_loaded = None


def _verify(path, expected):
    path = Path(path)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Phase14 artifact hash mismatch: {path}')


def load_adapter(manifest_path):
    """Verify the complete emitted artifact set, then register void fake ops.

    The process-static BINDAHEAD_FUSION14_MODE must be set before this call.
    Call torch.ops.bindahead_fusion14.prepare(reference) eagerly on each CUDA
    device before capture. Explicit run_mode is for qualification/native
    comparisons; production run keeps the arm constant for the server process.
    """
    global _loaded
    path = Path(manifest_path).resolve(strict=True)
    manifest_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if _loaded is not None:
        if _loaded['manifest_sha256'] != manifest_sha:
            raise RuntimeError('Cannot replace the Phase14 adapter in a live process')
        return _loaded['manifest']
    record = json.loads(path.read_text())
    if record.get('schema') != 'bindahead.phase14.fusion-adapter-build.v1' or record.get('emit_only'):
        raise ValueError('Expected a compiled Phase14 adapter manifest')
    for key in ('library', 'source'):
        _verify(record[key], record[key + '_sha256'])
    inputs = record['input']
    _verify(inputs['input_manifest'], inputs['input_manifest_sha256'])
    for artifact in inputs['artifacts']:
        for key in ('source', 'cubin'):
            _verify(artifact[key], artifact[key + '_sha256'])
        if 'compiler_manifest' in artifact:
            _verify(artifact['compiler_manifest'], artifact['compiler_manifest_sha256'])
    for receipt in inputs.get('source_receipts', []):
        _verify(receipt['path'], receipt['path_sha256'])
    import torch
    torch.ops.load_library(record['library'])

    @torch.library.register_fake('bindahead_fusion14::prepare')
    def fake_prepare(reference):
        return None

    @torch.library.register_fake('bindahead_fusion14::run')
    def fake_run(input, intermediate, q, scale_backing):
        return None

    @torch.library.register_fake('bindahead_fusion14::run_mode')
    def fake_run_mode(input, intermediate, q, scale_backing, mode):
        return None

    _loaded = dict(manifest=record, manifest_sha256=manifest_sha)
    return record
