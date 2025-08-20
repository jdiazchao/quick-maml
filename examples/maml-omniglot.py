import os
import yaml
import torch
import wandb
import argparse
from box import Box, ConfigBox
from tqdm import tqdm

from torch.optim import Adam
from torchvision import transforms
from torch.utils.data import DataLoader

from quick_maml.datasets.omniglot import OmniglotTask
from quick_maml.plus import MAMLPlus
from quick_maml.utils.torch import OptimizerBuilder
from quick_maml.models.conv import ConvNet2d


def main(data_dir: str | os.PathLike, cfg: Box, device: torch.device = None):

    # MARK: Dataset

    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    train_dataset = OmniglotTask(
        n=cfg.dataset.n_way,
        k=cfg.dataset.k_shot,
        q=cfg.dataset.q_shot,
        dir=data_dir,
        transform=transform,
        train=True,
        shuffle=True,
        loader_size=cfg.maml.num_tasks
    )
    val_dataset = OmniglotTask(
        n=cfg.dataset.n_way,
        k=cfg.dataset.k_shot,
        q=cfg.dataset.q_shot,
        dir=data_dir,
        transform=transform,
        train=False,
        shuffle=False,
        loader_size=cfg.maml.val_num_tasks
    )

    train_loader = DataLoader(train_dataset, collate_fn=lambda x: x[0])
    val_loader = DataLoader(val_dataset, collate_fn=lambda x: x[0])

    # MARK: Model

    def model_builder():
        if cfg.model.type == 'convnet':
            return ConvNet2d(
                num_labels=cfg.dataset.n_way,
                in_channels=1,
                layers=cfg.model.layers
            )
        else:
            raise ValueError

    # MARK: Training

    if cfg.optimizer.type == 'adam':
        optimizer_type = Adam

    optimizer_builder = OptimizerBuilder(optimizer_type, cfg.optimizer.lr)

    maml = MAMLPlus(
        model=model_builder().to(device),
        optimizer_builder=optimizer_builder,
        taskloader=train_loader,
        in_itr=cfg.maml.inner_it,
        start_in_lr=cfg.maml.start_inner_lr,
        model_builder=model_builder
    )

    train_it = cfg.maml.iter
    eval_every = cfg.maml.eval_every
    running_loss = 0.

    run = wandb.init(
        project="omniglot-test",
        config={
            'lr': cfg.optimizer.lr,
            'in_it': cfg.maml.inner_it,
            'start_in_lr': cfg.maml.start_inner_lr,
            'first_order_it': cfg.maml.first_order_it,
            'optimizer': cfg.optimizer.type,
            'model': cfg.model.type,
        }
    )

    pbar = tqdm(range(1, train_it + 1))
    for i in pbar:
        first_order = i <= cfg.maml.first_order_it
        should_eval = i == 1 or i == train_it or i % eval_every == 0

        meta_loss, log = maml.outer_loop(first_order=first_order, show=False, return_log=True)
        running_loss += meta_loss

        if should_eval:
            _, val_log = maml.eval(val_loader, show=False)
            log.update(val_log)
            pbar.set_postfix(meta_loss=(running_loss / eval_every))
            running_loss = 0.

        run.log(log, step=i)

    run.finish()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="MAML on Omniglot dataset")
    p.add_argument("--config-file", type=str)
    p.add_argument("--data-dir", type=str, default='data/omniglot')
    p.add_argument("--device", type=str, default='cpu')
    args = p.parse_args()

    with open(args.config_file) as f:
        cfg = Box(yaml.safe_load(f))
        ConfigBox

    main(data_dir=args.data_dir, cfg=cfg, device=torch.device(args.device))