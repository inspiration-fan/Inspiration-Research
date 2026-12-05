"""Small public interface to the unchanged shared native adapter."""
from .api import module, read

class Provider:
    """Prepare eagerly, then launch into caller-owned preallocated buffers.

    No serving hook is installed. The application owns unsupported-case fallback.
    One native manifest is allowed per process by the frozen loader.
    """
    def __init__(self, manifest):
        record=read(manifest)
        self.manual_available=not record['input'].get('provenance',{}).get('manual_is_generated_alias',True)
        self.loader=module('phase14_fusion_adapter')
        self.manifest=self.loader.load_adapter(manifest)

    def prepare(self, reference):
        import torch
        torch.ops.bindahead_fusion14.prepare(reference)

    def run(self, input, intermediate, q, scales, mode='generated'):
        import torch
        allowed=['generated','materialized']+(['manual'] if self.manual_available else [])
        if mode not in allowed:
            raise ValueError('Mode must have an independently supplied artifact: '+repr(allowed))
        torch.ops.bindahead_fusion14.run_mode(input,intermediate,q,scales,mode)
