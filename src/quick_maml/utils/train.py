import torch
from torch import nn
from tqdm import tqdm
from typing import Callable
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from quick_maml.utils.torch import to_device, default_criterion


def train_one_epoch(
    model: nn.Module,
    *,
    optimizer: Optimizer,
    dataloader: DataLoader,
    criterion: Callable = None,
    device: torch.device = None,
    title: str = None,
    show: bool = True
) -> None:
    device = device or next(model.parameters()).device
    model.to(device)

    if criterion is None:
        criterion = default_criterion(model)

    model.train()
    loader = dataloader if not(show) else \
        tqdm(dataloader, desc=(title or 'Training'), total=len(dataloader))
    
    for input, target in loader:
        input = to_device(input, device)
        target = to_device(target, device)

        optimizer.zero_grad()
        out = model(input)
        loss = criterion(out, target)
        loss.backward()
        optimizer.step()

        lr = optimizer.param_groups[0]['lr']
        if show:
            loader.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")