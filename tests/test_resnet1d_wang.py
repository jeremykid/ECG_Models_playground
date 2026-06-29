import torch
import torch.nn as nn

from Torch_ResNet1D_Wang import resnet1d_wang


def test_default_wang_architecture_and_output_shape():
    model = resnet1d_wang(input_channels=12, num_classes=5)
    model.eval()

    assert model[0].in_channels == 12
    assert model[0].out_channels == 128
    assert model[0].kernel_size == (7,)
    assert model[0].stride == (1,)
    assert not any(isinstance(model[index], nn.MaxPool1d) for index in range(3))

    assert len(model[3]) == len(model[4]) == len(model[5]) == 1
    for stage in (model[3], model[4], model[5]):
        assert stage[0].conv1.kernel_size == (5,)
        assert stage[0].conv2.kernel_size == (3,)

    assert model[3][0].stride == 1
    assert model[4][0].stride == 2
    assert model[5][0].stride == 2

    with torch.no_grad():
        output = model(torch.randn(2, 12, 257))

    assert output.shape == (2, 5)


def test_wang_factory_accepts_input_and_head_overrides():
    model = resnet1d_wang(
        input_channels=8,
        num_classes=4,
        inplanes=32,
        kernel_size=[7, 5],
        kernel_size_stem=9,
        stride_stem=2,
        pooling_stem=True,
        lin_ftrs_head=[16],
        ps_head=0.0,
        bn_head=False,
    )
    model.eval()

    assert model[0].in_channels == 8
    assert model[0].out_channels == 32
    assert model[0].kernel_size == (9,)
    assert model[0].stride == (2,)
    assert isinstance(model[3], nn.MaxPool1d)
    assert model[4][0].conv1.kernel_size == (7,)
    assert model[4][0].conv2.kernel_size == (5,)

    with torch.no_grad():
        output = model(torch.randn(3, 8, 321))

    assert output.shape == (3, 4)


def test_output_layer_can_be_replaced():
    model = resnet1d_wang(input_channels=12, num_classes=5, ps_head=0.0)
    output_layer = model.get_output_layer()

    assert isinstance(output_layer, nn.Linear)
    assert output_layer.in_features == 256
    assert output_layer.out_features == 5

    model.set_output_layer(nn.Linear(output_layer.in_features, 7))
    model.eval()

    with torch.no_grad():
        output = model(torch.randn(2, 12, 129))

    assert output.shape == (2, 7)


def test_backward_produces_finite_gradients():
    model = resnet1d_wang(
        input_channels=2,
        num_classes=3,
        inplanes=16,
        ps_head=0.0,
    )
    output = model(torch.randn(2, 2, 129))
    output.square().mean().backward()

    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
