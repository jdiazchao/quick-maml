import copy
import torch
from tqdm import tqdm
from itertools import chain
from torch import nn, autograd
import torch.nn.functional as F
from typing import Any, Callable
from torch.func import functional_call
from torch.utils.data import DataLoader
from collections import OrderedDict, defaultdict

from quick_maml.utils.train import train_one_epoch
from quick_maml.utils.torch import (
    to_device, copy_model_weights,
    default_accuracy, default_criterion,
    ListDataset, OptimizerBuilder
)


class MAMLPlus():
    def __init__(
        self,
        model: nn.Module,
        optimizer_builder: OptimizerBuilder,
        taskloader: DataLoader,
        *,
        in_itr: int = 10,
        start_in_lr: float = 1e-2,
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
        self.model_builder = model_builder

        self.in_itr = in_itr
        self.start_in_lr = start_in_lr

        self.device = device or next(self.model.parameters()).device
        self.model.to(self.device)

        self.log_v = nn.Parameter(torch.zeros(in_itr + 1))
        self.layers = [n for n, _ in self.model.named_parameters()]
        self.in_lr = nn.Parameter(torch.full((len(self.layers), in_itr), start_in_lr).log())

        MetaBatchNorm.replace(self.model, n=in_itr)

        self.optimizer = optimizer_builder(
            chain(self.model.parameters(), [self.log_v, self.in_lr]))
    
    def outer_loop(self, first_order: bool = False, show: bool = True, return_log: bool = False):
        self.model.train()
        running_logs = {}
        meta_loss = n_tasks = 0.

        self.optimizer.zero_grad(set_to_none=True)
        loader = tqdm(self.taskloader) if show else self.taskloader
        for task in loader:
            # TODO: Introduce temperature?
            v = torch.softmax(self.log_v, dim=0)
            loss, stats = self.inner_loop(task, v, first_order, return_log)
            loss.backward(); meta_loss += loss.item()
            n_tasks += 1

            if return_log:
                with torch.no_grad():
                    for k, lst in stats.items():
                        vec = torch.stack(lst)
                        running_logs[k] = vec + \
                            running_logs.get(k, torch.zeros_like(vec, device=self.device))

        meta_loss /= n_tasks 
        self.optimizer.step()

        if return_log:
            with torch.no_grad():
                log = {
                    'meta_loss': meta_loss,
                    'other/in_lr_mean': self.in_lr.exp().mean().item(),
                    'other/in_lr_std': self.in_lr.exp().std().item(),
                }
                avg = {
                    k: (l / n_tasks).detach().cpu()
                    for k, l in running_logs.items()
                }
                for k, l in avg.items():
                    for i in range(l.numel()):
                        log[f'inner/{k}/{i}'] = l[i].item()
                for i in range(v.numel()):
                    log[f'other/v/{i}'] = v[i].detach().item()

            return meta_loss, log

        return meta_loss, None

    def inner_loop(self, task, v, first_order, return_log=False):
        x_s, y_s, x_q, y_q = to_device(task, self.device)
        copy_w = copy_model_weights(self.model, detach=False)

        stats = defaultdict(list)

        loss_q, acc_q = self.loss(copy_w, x_q, y_q, it=0, return_accuracy=return_log)
        if return_log:
            stats['query/loss'].append(loss_q.detach())
            stats['query/acc'].append(acc_q.detach())
        ms_loss = v[0] * loss_q

        for i in range(self.in_itr):
            loss_s, acc_s = self.loss(copy_w, x_s, y_s, it=i, return_accuracy=return_log)
            if return_log:
                stats['support/loss'].append(loss_s.detach())
                stats['support/acc'].append(acc_s.detach())
            grads = autograd.grad(loss_s, copy_w.values(), create_graph=not(first_order))

            copy_w = self.sgd(copy_w, grads, i)

            loss_q, acc_q = self.loss(copy_w, x_q, y_q, it=i+1, return_accuracy=return_log)
            if return_log:
                stats['query/loss'].append(loss_q.detach())
                stats['query/acc'].append(acc_q.detach())
            ms_loss += v[i+1] * loss_q

        return ms_loss, stats
    
    def eval(self, taskloader: DataLoader, show: bool = True):
        self.model.train()
        running_logs = {}
        meta_loss = n_tasks = 0.

        loader = tqdm(taskloader) if show else taskloader
        for task in loader:
            # TODO: Introduce temperature?
            v = torch.softmax(self.log_v, dim=0)
            loss, stats = self.inner_loop(task, v, first_order=True, return_log=True)
            meta_loss += loss.item(); n_tasks += 1

            with torch.no_grad():
                for k, lst in stats.items():
                    vec = torch.stack(lst)
                    running_logs[k] = vec + \
                        running_logs.get(k, torch.zeros_like(vec, device=self.device))

        meta_loss /= n_tasks
        with torch.no_grad():
            log = {
                'val/meta_loss': meta_loss
            }
            avg = {
                k: (l / n_tasks).detach().cpu()
                for k, l in running_logs.items()
            }
            for k, l in avg.items():
                for i in range(l.numel()):
                    log[f'val/{k}/{i}'] = l[i].item()

        return meta_loss, log
    
    def fine_tune(
        self,
        dataloader: DataLoader | list[Any],
        *,
        optimizer_builder: OptimizerBuilder = OptimizerBuilder(lr=1e-2),
        itr: int = 10,
        criterion: Callable = None,
        device: torch.device = None,
        show: bool = True
    ) -> nn.Module:
        device = device or self.device

        if isinstance(dataloader, list):
            dataset = ListDataset(dataloader)
            dataloader = DataLoader(dataset)

        model = self.copy_model(device).train()
        optimizer = optimizer_builder(model.parameters())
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
        if self.model_builder is not None:
            model: nn.Module = self.model_builder().to(device)
            model.load_state_dict(self.model.state_dict())
        else:
            model = copy.deepcopy(self.model).to(device)
        return model
    
    def loss(self, weights, x, y, it, return_accuracy=False):
        logits = self.functional_forward(weights, x, it)
        loss = self.criterion(logits, y)
        if return_accuracy and self.accuracy_fn is not None:
            acc = self.accuracy_fn(logits, y)
            return loss, acc
        return loss, None
    
    def functional_forward(self, weights, x, it):
        MetaBatchNorm.write_metadata(self.model, it)
        logits = functional_call(self.model, weights, (x,))
        MetaBatchNorm.default_metadata(self.model)
        return logits
    
    def sgd(self, weights, grads, it):
        if isinstance(weights, dict):
            update = OrderedDict()
            for (k, w), g, lr_idx in zip(weights.items(), grads, range(len(self.layers))):
                if '.weight' in k or '.bias' in k:
                    mod_key = k.rsplit('.', 1)[0]
                    if isinstance(self.model.get_submodule(mod_key), MetaBatchNorm):
                        update[k] = w
                        continue
                lr = self.in_lr[lr_idx, it].exp()
                update[k] = w - lr * g
            return update
        else:
            raise TypeError("Expected weights of type dict")
        

class MetaBatchNorm(nn.Module):
    def __init__(
        self,
        num_features: int,
        n: int,
        dim: int = 2,
        eps: float = 1e-5,
        momentum: float = 0.1,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.num_features = num_features
        self.n = n
        self.dim = dim
        self.eps = eps
        self.momentum = momentum
        self._maml_it = None

        self.weight = nn.Parameter(torch.ones((n+1, num_features), **factory_kwargs))
        self.bias = nn.Parameter(torch.zeros((n+1, num_features), **factory_kwargs))

        self.register_buffer("running_mean", torch.zeros((n+1, num_features), **factory_kwargs))
        self.register_buffer("running_var", torch.ones((n+1, num_features), **factory_kwargs))

    def forward(self, x):
        self._check_input_dim(x)
        idx = self.n if self._maml_it is None else self._maml_it
        rm = self.running_mean[idx]
        rv = self.running_var [idx]
        w = self.weight[idx]
        b = self.bias[idx]
        return F.batch_norm(
            input=x,
            running_mean=rm,
            running_var=rv,
            weight=w,
            bias=b,
            training=self.training,
            momentum=self.momentum,
            eps=self.eps
        )
    
    def _check_input_dim(self, x):
        if self.dim == 1:
            if x.dim() != 2 and x.dim() != 3:
                raise ValueError(f"expected 2D or 3D input (got {x.dim()}D input)")
        elif self.dim == 2:
            if x.dim() != 4:
                raise ValueError(f"expected 4D input (got {x.dim()}D input)")
        elif self.dim == 3:
            if x.dim() != 5:
                raise ValueError(f"expected 5D input (got {x.dim()}D input)")
        else:
            raise ValueError(f"invalid dim={self.dim}, must be one of {{1, 2, 3}}")
    
    @classmethod
    def replace(cls, module: nn.Module, n: int):
        dim = {
            nn.BatchNorm1d: 1,
            nn.BatchNorm2d: 2,
            nn.BatchNorm3d: 3
        }
        for key, child in module.named_children():
            if isinstance(child, tuple(dim.keys())):
                meta = cls(
                    num_features=child.num_features,
                    n=n, dim=dim[type(child)],
                    eps=child.eps,
                    momentum=child.momentum,
                    device=child.weight.device,
                    dtype=child.weight.dtype
                ).to(child.weight.device)
                setattr(module, key, meta)
            else:
                cls.replace(child, n)

    @classmethod
    def write_metadata(cls, module: nn.Module, it: int):
        for _, child in module.named_children():
            if hasattr(child, "_maml_it"):
                child._maml_it = it
            else:
                cls.write_metadata(child, it)

    @classmethod
    def default_metadata(cls, module: nn.Module):
        cls.write_metadata(module, it=None)