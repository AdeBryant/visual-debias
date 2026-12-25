import unittest
import numpy as np
from visual_debias.tile_api import PositionField
try:import torch
except ImportError:torch=None
from visual_debias.torch_adapter import TorchPositionField

@unittest.skipUnless(torch is not None,"Optional PyTorch not installed")
class TorchAdapterTests(unittest.TestCase):
    def test_cpu_parity(self):
        rng=np.random.default_rng(42);f=PositionField(rng.normal(size=(12,5))*.1,(3,4),"model",("cal",),{})
        x=rng.normal(size=(3,4,5)).astype(np.float32)
        valid=np.ones((3,4),bool);valid[0,0]=False;x[0,0]=np.nan
        expected=f.apply(x,encoder_id="model",strength=.7,valid=valid)
        y=TorchPositionField(f).apply(torch.from_numpy(x),encoder_id="model",strength=.7,valid=torch.from_numpy(valid))
        np.testing.assert_allclose(y.numpy(),expected,atol=2e-7)
        self.assertEqual(y.dtype,torch.float32)
        with self.assertRaises(ValueError):TorchPositionField(f).apply(torch.from_numpy(x),encoder_id="other")
