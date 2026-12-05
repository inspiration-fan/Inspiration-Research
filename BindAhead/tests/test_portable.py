import copy
import json
from pathlib import Path
import tempfile
import unittest
from bindahead import api

class PortableTests(unittest.TestCase):
    def test_frozen_sources_and_bundled_byte_replay(self):
        self.assertTrue(api.verify_sources()['passed'])
        for name in ['silu','gelu_tanh']:
            result=api.validate(name)
            self.assertEqual(result['bundled_registration'],name)
            self.assertFalse(result['semantic_validation'])

    def mutate(self,change):
        reg=api.read(api.registration_path('gelu_tanh'))
        change(reg)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'registration.json';api.write(path,reg)
            return api.validate(path)

    def test_mutated_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.mutate(lambda r:r['producer']['functions'][0].update(sha256='0'*64))

    def test_empty_witness_rejected_by_wrapper(self):
        with self.assertRaises(ValueError):
            self.mutate(lambda r:r['producer']['source_witnesses'][0].update(fragments=[]))

    def test_missing_dependency_rejected(self):
        with self.assertRaises(ValueError):
            self.mutate(lambda r:r['producer'].update(functions=r['producer']['functions'][1:]))

    def test_typed_dispatch_value_is_not_semantically_proved(self):
        result=self.mutate(lambda r:r['producer']['root']['arguments'][4].update(float=1))
        self.assertEqual(result['qualification_status'],'unqualified-registration')
        self.assertFalse(result['semantic_validation'])

    def test_changed_layout_rejected(self):
        with self.assertRaises(ValueError):
            self.mutate(lambda r:r['producer']['layout'].update(column_offsets_widths=[1,0]))

    def test_emit_and_shape_binding_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            api.emit('gelu_tanh',base/'emitted')
            result=api.bind(base/'emitted/recipe.json',1,10240,base/'static')
            binder=api.module('provider_binding')
            self.assertTrue(binder.guard(result['binding'],dict(dim_x=10240,dim_y=1)))
            self.assertFalse(binder.guard(result['binding'],dict(dim_x=10240,dim_y=4)))
            self.assertEqual((base/'emitted/producer.cu').read_bytes(),(base/'static/producer.cu').read_bytes())
            self.assertEqual((base/'emitted/consumer.cu').read_bytes(),(base/'static/consumer.cu').read_bytes())

    def test_recipe_rejects_modified_generated_source(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            api.emit('gelu_tanh',base/'emitted')
            p=base/'emitted/generated.cu';p.write_text(p.read_text()+'\n')
            with self.assertRaises(ValueError):
                api.bind(base/'emitted/recipe.json',1,10240,base/'static')

if __name__=='__main__':unittest.main()
