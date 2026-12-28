import tempfile
import unittest
from pathlib import Path
import numpy as np
from visual_debias import write_raw_features, open_feature_array, TorchFeatureRowBatch
try:
    import torch
except ImportError:
    torch = None

@unittest.skipUnless(torch is not None, "optional PyTorch not installed")
class TorchFeatureRowsTests(unittest.TestCase):
    def verify(self,device):
        with tempfile.TemporaryDirectory() as tmp:
            for bits in (4,8):
                for d in (1,63,64,65,129,384):
                    for sparse in (False,True):
                        with self.subTest(bits=bits,d=d,sparse=sparse,device=device):
                            rng=np.random.default_rng(18)
                            x=rng.normal(size=(5,7,d)).astype(np.float32);x[0,0]=0
                            mask=np.ones((5,7),bool);mask[1,2]=False;mask[4,1]=False
                            p=Path(tmp)/f"store-{bits}-{d}-{sparse}"
                            write_raw_features(p,x,bits=bits,valid=mask if sparse else None)
                            with open_feature_array(p) as a:
                                ref=list(a.iter_rows(chunk_rows=7))
                                batches=list(a.iter_torch_rows(device=device,chunk_rows=7))
                                self.assertEqual(len(ref),len(batches))
                                for r,b in zip(ref,batches):
                                    self.assertIsInstance(b,TorchFeatureRowBatch)
                                    self.assertEqual(b.values.dtype,torch.float32)
                                    self.assertEqual(b.values.device.type,device)
                                    np.testing.assert_array_equal(b.coordinates,r.coordinates)
                                    np.testing.assert_array_equal(b.values.cpu().numpy(),r.values)
                                for invalid in (True,0,-1,1.25):
                                    with self.assertRaises(ValueError):next(a.iter_torch_rows(chunk_rows=invalid))
                                with self.assertRaises(ValueError):next(a.iter_torch_rows(device="meta"))
                                gen=a.iter_torch_rows(device=device,chunk_rows=2);first=next(gen)
                                expected=first.values.cpu().numpy().copy();a.close()
                                np.testing.assert_array_equal(first.values.cpu().numpy(),expected)
                                with self.assertRaises(ValueError):next(gen)

    def test_cpu(self):
        self.verify("cpu")

    def test_cuda(self):
        if not torch.cuda.is_available():self.skipTest("no CUDA")
        self.verify("cuda")

if __name__=="__main__":
    unittest.main()

