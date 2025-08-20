import torch
from typing import Any
from torch import optim, nn
import torch.nn.functional as F
from torch.optim import Optimizer
from collections import OrderedDict
from torch.utils.data import Dataset
from torch.optim.optimizer import ParamsT


def to_device(x, device: torch.device):
    if isinstance(x, list):
        return [to_device(i, device) for i in x]
    elif isinstance(x, tuple):
        return tuple([to_device(i, device) for i in x])
    else:
        return x.to(device)


class OptimizerBuilder:
    def __init__(
        self,
        optimizer_type: type[Optimizer] = optim.Adam,
        lr: float = 1e-3,
        optimizer_kwargs: dict[str: Any] = None
    ) -> None:
        self.optimizer_type = optimizer_type
        self.optimizer_kwargs = {} if optimizer_kwargs is None else optimizer_kwargs.copy()
        self.optimizer_kwargs.setdefault('lr', lr)
        
    def __call__(self, params: ParamsT) -> Optimizer:
        return self.optimizer_type(params, **self.optimizer_kwargs)
    

def copy_model_weights(
    obj: nn.Module | dict | list,
    *,
    to_list: bool = False,
    detach: bool = True,
    requires_grad: bool = True
) -> dict | list:
    def transform(x):
        if detach:
            x = x.detach()
        x = x.clone()
        x.requires_grad_(requires_grad)
        return x

    if isinstance(obj, nn.Module):
        items = obj.named_parameters() if not to_list else obj.parameters()
    elif isinstance(obj, dict):
        items = obj.items() if not to_list else obj.values()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj) if not to_list else obj
    else:
        raise TypeError("Expected obj of type torch.nn.Module, dict, list, or tuple")

    if to_list:
        return [transform(i) for i in items]
    else:
        return OrderedDict((k, transform(i)) for k, i in items)
    

class ListDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)
    

def default_criterion(model):
    if hasattr(model, 'forward_loss'):
        return model.forward_loss()
    else:
        def _loss(x, y):
            return F.cross_entropy(model(x), y)
        return _loss
    
def default_accuracy(model):
    if hasattr(model, 'forward_accuracy'):
        return model.forward_accuracy()
    return None