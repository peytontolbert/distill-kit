from typing import List, Union, Tuple, Optional, Sequence, TypeVar

import numpy as np
import torch


T = TypeVar("T", bound=torch.Tensor)
TensorLike = Union[List, np.ndarray, torch.Tensor]
Shape = Union[Tuple[int, ...], List[int]]


class TensorOps:
    @staticmethod
    def create_tensor(
        data: TensorLike,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if not isinstance(data, (list, np.ndarray, torch.Tensor)):
            raise TypeError("Data must be a list, numpy array, or tensor")
        if isinstance(data, (list, np.ndarray)) and len(data) == 0:
            raise ValueError("Data cannot be empty")

        if isinstance(data, torch.Tensor):
            tensor = data
        elif isinstance(data, np.ndarray):
            tensor = torch.from_numpy(data)
        else:
            tensor = torch.tensor(data)

        if dtype is not None:
            tensor = tensor.to(dtype)
        if device is not None:
            tensor = tensor.to(device)
        return tensor

    @staticmethod
    def batch_dot(tensor_a: torch.Tensor, tensor_b: torch.Tensor) -> torch.Tensor:
        if tensor_a.dim() != 2 or tensor_b.dim() != 2:
            raise ValueError("Tensors must be 2D (batch_size, n)")
        if tensor_a.shape != tensor_b.shape:
            raise ValueError("Tensor shapes must match")
        return torch.sum(tensor_a * tensor_b, dim=1)

    @staticmethod
    def normalize(tensor: torch.Tensor, dim: int = 1, eps: float = 1e-12) -> torch.Tensor:
        if dim >= tensor.dim():
            raise ValueError(f"Invalid dimension {dim} for tensor of dim {tensor.dim()}")
        return tensor / (tensor.norm(dim=dim, keepdim=True) + eps)

    @staticmethod
    def reshape_batch(tensor: torch.Tensor, batch_size: int, shape: Shape) -> torch.Tensor:
        total_size = int(batch_size * int(np.prod(shape)))
        if tensor.numel() != total_size:
            raise ValueError(f"Tensor size {tensor.numel()} doesn't match target size {total_size}")
        return tensor.view(batch_size, *shape)

    @staticmethod
    def concatenate(tensor_list: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
        if not tensor_list:
            raise ValueError("Tensor list cannot be empty")
        return torch.cat(tensor_list, dim=dim)

    @staticmethod
    def split_batch(tensor: torch.Tensor, batch_size: int) -> List[torch.Tensor]:
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")
        if batch_size > tensor.size(0):
            raise ValueError("Batch size cannot be larger than tensor size")
        return torch.split(tensor, batch_size, dim=0)

    @staticmethod
    def type_convert(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return tensor.to(dtype)

    @staticmethod
    def gather_along_dim(tensor: torch.Tensor, indices: torch.Tensor, dim: int) -> torch.Tensor:
        if dim >= tensor.dim():
            raise ValueError(f"Invalid dimension {dim} for tensor of dim {tensor.dim()}")
        return torch.gather(tensor, dim, indices)

    @staticmethod
    def masked_fill(tensor: torch.Tensor, mask: torch.Tensor, value: float) -> torch.Tensor:
        if tensor.shape != mask.shape:
            raise ValueError("Tensor and mask shapes must match")
        return tensor.masked_fill(mask, value)


tensor_ops = TensorOps()


