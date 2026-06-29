"""Pure-PyTorch implementation of the ResNet1D Wang ECG classifier.

Adapted from ``helme/ecg_ptbxl_benchmarking`` at commit
``cdbf4e66d7e57d9b6a2657b6024716212b8d0afa``. The upstream implementation is
licensed under GPL-3.0. The fastai-based classification head has been replaced
with an equivalent implementation using only PyTorch.
"""

from collections.abc import Sequence

import torch
import torch.nn as nn


__all__ = ["BasicBlock1d", "ResNet1d", "resnet1d_wang"]


class AdaptiveConcatPool1d(nn.Module):
    """Concatenate adaptive max and average pooling along the channel axis."""

    def __init__(self, size=1):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool1d(size)
        self.avg_pool = nn.AdaptiveAvgPool1d(size)

    def forward(self, x):
        return torch.cat((self.max_pool(x), self.avg_pool(x)), dim=1)


class Flatten(nn.Module):
    """Flatten all dimensions except the batch dimension."""

    def forward(self, x):
        return x.reshape(x.size(0), -1)


def _listify(value):
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def _bn_drop_lin(in_features, out_features, batch_norm, dropout, activation):
    layers = []
    if batch_norm:
        layers.append(nn.BatchNorm1d(in_features))
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(in_features, out_features))
    if activation is not None:
        layers.append(activation)
    return layers


def create_head1d(
    num_features,
    num_classes,
    lin_ftrs=None,
    ps=0.5,
    bn_final=False,
    bn=True,
    act="relu",
    concat_pooling=True,
):
    """Create the configurable classification head used by the upstream model."""

    pooled_features = 2 * num_features if concat_pooling else num_features
    if lin_ftrs is None:
        linear_features = [pooled_features, num_classes]
    else:
        linear_features = [pooled_features, *lin_ftrs, num_classes]

    dropout_values = _listify(ps)
    if len(dropout_values) == 1:
        dropout_values = (
            [dropout_values[0] / 2] * (len(linear_features) - 2)
            + dropout_values
        )

    activations = [
        nn.ReLU(inplace=True) if act == "relu" else nn.ELU(inplace=True)
        for _ in range(len(linear_features) - 2)
    ]
    activations.append(None)

    layers = [
        AdaptiveConcatPool1d() if concat_pooling else nn.MaxPool1d(2),
        Flatten(),
    ]
    for in_features, out_features, dropout, activation in zip(
        linear_features[:-1],
        linear_features[1:],
        dropout_values,
        activations,
    ):
        layers.extend(
            _bn_drop_lin(
                in_features,
                out_features,
                batch_norm=bn,
                dropout=dropout,
                activation=activation,
            )
        )

    if bn_final:
        layers.append(nn.BatchNorm1d(linear_features[-1], momentum=0.01))
    return nn.Sequential(*layers)


def conv(in_planes, out_planes, stride=1, kernel_size=3):
    """Create a same-padded 1D convolution."""

    return nn.Conv1d(
        in_planes,
        out_planes,
        kernel_size=kernel_size,
        stride=stride,
        padding=(kernel_size - 1) // 2,
        bias=False,
    )


class BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        kernel_size=(3, 3),
        downsample=None,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = [kernel_size, kernel_size // 2 + 1]

        self.conv1 = conv(
            inplanes,
            planes,
            stride=stride,
            kernel_size=kernel_size[0],
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv(planes, planes, kernel_size=kernel_size[1])
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)
        return out


class ResNet1d(nn.Sequential):
    """One-dimensional adaptation of the torchvision ResNet."""

    def __init__(
        self,
        block,
        layers,
        kernel_size=3,
        num_classes=2,
        input_channels=3,
        inplanes=64,
        fix_feature_dim=True,
        kernel_size_stem=None,
        stride_stem=2,
        pooling_stem=True,
        stride=2,
        lin_ftrs_head=None,
        ps_head=0.5,
        bn_final_head=False,
        bn_head=True,
        act_head="relu",
        concat_pooling=True,
    ):
        self.inplanes = inplanes
        model_layers = []

        if kernel_size_stem is None:
            kernel_size_stem = (
                kernel_size[0] if isinstance(kernel_size, list) else kernel_size
            )

        model_layers.extend(
            [
                nn.Conv1d(
                    input_channels,
                    inplanes,
                    kernel_size=kernel_size_stem,
                    stride=stride_stem,
                    padding=(kernel_size_stem - 1) // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(inplanes),
                nn.ReLU(inplace=True),
            ]
        )
        if pooling_stem:
            model_layers.append(nn.MaxPool1d(kernel_size=3, stride=2, padding=1))

        for index, block_count in enumerate(layers):
            if index == 0:
                model_layers.append(
                    self._make_layer(
                        block,
                        inplanes,
                        block_count,
                        kernel_size=kernel_size,
                    )
                )
            else:
                planes = inplanes if fix_feature_dim else (2**index) * inplanes
                model_layers.append(
                    self._make_layer(
                        block,
                        planes,
                        block_count,
                        stride=stride,
                        kernel_size=kernel_size,
                    )
                )

        head_features = (
            inplanes if fix_feature_dim else (2 ** len(layers)) * inplanes
        ) * block.expansion
        model_layers.append(
            create_head1d(
                head_features,
                num_classes,
                lin_ftrs=lin_ftrs_head,
                ps=ps_head,
                bn_final=bn_final_head,
                bn=bn_head,
                act=act_head,
                concat_pooling=concat_pooling,
            )
        )

        super().__init__(*model_layers)

    def _make_layer(self, block, planes, blocks, stride=1, kernel_size=3):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                kernel_size,
                downsample,
            )
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def get_layer_groups(self):
        return self[6], self[-1]

    def get_output_layer(self):
        return self[-1][-1]

    def set_output_layer(self, layer):
        self[-1][-1] = layer


def resnet1d_wang(**kwargs):
    """Construct the Wang-style ResNet1D ECG classifier."""

    kwargs.setdefault("kernel_size", [5, 3])
    kwargs.setdefault("kernel_size_stem", 7)
    kwargs.setdefault("stride_stem", 1)
    kwargs.setdefault("pooling_stem", False)
    kwargs.setdefault("inplanes", 128)
    return ResNet1d(BasicBlock1d, [1, 1, 1], **kwargs)
