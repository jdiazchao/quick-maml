import torch
import argparse
from torch import nn


class ConvNet2d(nn.Module):

    default_hidden_dim = 16

    def __init__(
        self,
        num_labels: int,
        in_channels: int = 3,
        layers: list[int] | int = 3
    ):
        super(ConvNet2d, self).__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        prev_dim = in_channels

        if isinstance(layers, int):
            layers = [self.default_hidden_dim * (2**i) for i in range(layers)]

        for hidden_dim in layers:
            self.convs.append(
                nn.Conv2d(
                    in_channels=prev_dim,
                    out_channels=hidden_dim,
                    kernel_size=3,
                    stride=1,
                    padding=1
                )
            )
            self.bns.append(nn.BatchNorm2d(hidden_dim))
            prev_dim = hidden_dim

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(layers[-1], num_labels)

    def forward(self, x):
        for conv, bn in zip(self.convs, self.bns):
            x = bn(conv(x))
            x = self.relu(x)
            x, _ = self.pool(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)
    
    def forward_loss(self):
        return nn.CrossEntropyLoss()
    
    def forward_accuracy(self):
        def _accuracy(x, y):
            pred = x.argmax(dim=1)
            return (pred == y).float().mean()
        return _accuracy
    

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Pre-built convolutional network.")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--height", type=int, default=84)
    p.add_argument("--width", type=int, default=84)
    p.add_argument("--device", type=str, default='cpu')
    args = p.parse_args()

    batch_size = args.batch_size
    frames = args.frames
    height, width = args.height, args.width
    device = torch.device(args.device)

    model = ConvNet2d(num_labels=10).to(device)
    input = torch.randn(batch_size, 3, height, width, device=device)
    
    out = model(input)
    print(out.shape)
