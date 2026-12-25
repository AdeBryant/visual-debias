"""Optional on-device PyTorch application of a frozen calibrated field."""
import numpy as np

class TorchPositionField:
    def __init__(self,field,*,device="cpu"):
        import torch
        from .tile_api import PositionField
        if not isinstance(field,PositionField):raise TypeError("Expected PositionField")
        self.encoder_id=field.encoder_id;self.tile_shape=field.tile_shape
        self.vectors=torch.tensor(np.array(field.vectors,copy=True),dtype=torch.float32,device=device)

    def apply(self,features,*,encoder_id,strength=1.,valid=None):
        import torch
        if encoder_id!=self.encoder_id:raise ValueError("Encoder ID does not match field")
        if not np.isfinite(strength) or not 0<=strength<=1:raise ValueError("Strength must be in [0,1]")
        if not isinstance(features,torch.Tensor) or features.device!=self.vectors.device:
            raise ValueError("Features must be a tensor on the field device")
        shape=tuple(features.shape);x=features
        if x.ndim==3 and tuple(x.shape[:2])==self.tile_shape:x=x.reshape(len(self.vectors),x.shape[-1])
        if tuple(x.shape)!=tuple(self.vectors.shape):raise ValueError("Feature shape mismatch")
        if valid is None:mask=torch.ones(len(x),dtype=torch.bool,device=x.device)
        else:
            if not isinstance(valid,torch.Tensor) or valid.dtype!=torch.bool or valid.device!=x.device:raise ValueError("Invalid mask")
            mask=valid.reshape(-1) if tuple(valid.shape)==self.tile_shape else valid
            if tuple(mask.shape)!=(len(x),):raise ValueError("Mask shape mismatch")
        with torch.inference_mode():
            result=torch.zeros_like(self.vectors)
            if bool(mask.any()):
                z=x[mask].float()
                n=torch.linalg.vector_norm(z,dim=1,keepdim=True)
                if not bool(torch.isfinite(z).all()) or bool((n<1e-8).any()):raise ValueError("Invalid input norm")
                y=z/n-strength*self.vectors[mask]
                n=torch.linalg.vector_norm(y,dim=1,keepdim=True)
                if not bool(torch.isfinite(y).all()) or bool((n<1e-8).any()):raise ValueError("Near-zero corrected embedding")
                result[mask]=y/n
        return result.reshape(shape)
