# Quick MAML

A lightweight PyTorch implementation of meta-learning training frameworks including
- [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://arxiv.org/abs/1703.03400) (MAML) 
- [How to train your MAML](https://arxiv.org/abs/1810.09502) (MAML++) 

Intended for intuitive experimentation and quick prototyping. Code by [Jorge Diaz Chao](https://jdiazchao.com).

## Setup
```bash
git clone https://github.com/jdiazchao/quick-maml.git
cd quick-maml
python -m pip install -e .
```

## Support

<table>
<tr>
<td valign="top">

| Frameworks |
| ---------- |
| [MAML](src/quick_maml/base.py) |
| [MAML++](src/quick_maml/plus.py) |

</td>
<td valign="top">

| Datasets |
| -------- |
| [Omniglot](src/quick_maml/datasets/omniglot.py) |

</td>
<td valign="top">

| Models |
| ------ |
| [ConvNet](src/quick_maml/models/conv.py) |

</td>
</tr>
</table>

## Example

To train a convolutional network with MAML++ on the Omniglot dataset and [W&B](https://wandb.ai) logging, run

```bash
python examples/maml-omniglot.py \
    --config-file configs/maml-omniglot-conv4.yaml \
    --data-dir DATA_DIR
```

## TO-DO

- [ ] Document experiment runs
- [ ] Write Omniglot download instructions and/or automate with script
- [ ] Write documentation for code