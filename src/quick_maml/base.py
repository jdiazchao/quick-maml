import copy
import torch
from tqdm import tqdm
from torch import nn, autograd
from typing import Any, Callable
from torch.optim import Optimizer
from collections import OrderedDict
from torch.func import functional_call
from torch.utils.data import DataLoader

from quick_maml.utils.train import train_one_epoch
from quick_maml.utils.torch import (
    to_device, copy_model_weights,
    default_accuracy, default_criterion,
    ListDataset, OptimizerBuilder
)


class MAML():
    def __init__(
        self,
        model: nn.Module,
        optimizer_builder: OptimizerBuilder,
        taskloader: DataLoader,
        *,
        in_itr: int = 10,
        in_lr: float = 1e-2,
        first_order: bool = False,
        criterion: Callable = None,
        accuracy_fn: Callable = None,
        model_builder: Callable[[], nn.Module] = None,
        device: torch.device = None
    ) -> None:
        self.model = model
        self.optimizer_builder = optimizer_builder
        self.taskloader = taskloader
        self.criterion = criterion or default_criterion(self.model)
        self.accuracy_fn = accuracy_fn or default_accuracy(self.model)
        self.constructor = model_builder

        self.in_itr = in_itr
        self.in_lr = in_lr
        self.first_order = first_order

        self.device = device or next(self.model.parameters()).device
        self.model.to(self.device)

        self.optimizer = optimizer_builder(self.model.parameters())
    
    def outer_loop(self, show: bool = True):
        loader = tqdm(self.taskloader) if show else self.taskloader
        meta_loss = n_tasks = 0.
        self.optimizer.zero_grad(set_to_none=True)
        for task in loader:
            x_s, y_s, x_q, y_q = to_device(task, self.device)
            opt_w = self.inner_loop(x_s, y_s)
            loss = self.loss(opt_w, x_q, y_q)
            loss.backward(); meta_loss += loss.item()
            n_tasks += 1
        meta_loss /= n_tasks 
        self.optimizer.step()
        return meta_loss

    def inner_loop(self, x, y):
        copy_w = copy_model_weights(self.model, detach=False)
        for _ in range(self.in_itr):
            loss = self.loss(copy_w, x, y)
            grads = autograd.grad(loss, copy_w.values(), create_graph=not(self.first_order))
            copy_w = self.sgd(copy_w, grads, self.in_lr)
        return copy_w
    
    def fine_tune(
        self,
        dataloader: DataLoader | list[Any],
        *,
        optimizer_builder: OptimizerBuilder = OptimizerBuilder(lr=1e-2),
        itr: int = 10,
        optimizer_type: type[Optimizer] = torch.optim.Adam,
        optimizer_kwargs: dict = None,
        criterion: Callable = None,
        device: torch.device = None,
        show: bool = True
    ) -> nn.Module:
        device = device or self.device
        _optimizer_kwargs = {} if optimizer_kwargs is None else optimizer_kwargs.copy()
        _optimizer_kwargs.setdefault('lr', lr)

        if isinstance(dataloader, list):
            dataset = ListDataset(dataloader)
            dataloader = DataLoader(dataset)

        model = self.copy_model(device)
        optimizer = optimizer_type(model.parameters(), **_optimizer_kwargs)
        for _ in range(itr):
            train_one_epoch(
                model,
                optimizer=optimizer,
                dataloader=dataloader,
                criterion=criterion,
                device=device,
                show=show
            )

        return model

    # MARK: Utils

    def copy_model(self, device: None):
        device = device or self.device
        if self.constructor is not None:
            model: nn.Module = self.constructor().to(device)
            model.load_state_dict(self.model.state_dict())
        else:
            model = copy.deepcopy(self.model).to(device)
        return model
    
    def loss(self, weights, x, y):
        logits = functional_call(self.model, weights, (x,))
        return self.criterion(logits, y)
    
    @staticmethod
    def sgd(weights, grads, lr):
        if isinstance(weights, dict):
            return OrderedDict(
                (k, w - lr * g) for (k, w), g in zip(weights.items(), grads)
            )
        elif isinstance(weights, list):
            return [w - lr * g for w, g in zip(weights, grads)]
        else:
            raise TypeError("Expected weights of type dict or list")