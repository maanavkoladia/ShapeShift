"""Ordered convolution and classifier GEMMs for TorchVision's ResNet-50 v1.5."""
from .model import Gemm, positive
from .scheduler import Layer


def resnet50_layers(batch=1):
    """Lower all 53 convolutions and the classifier for 224×224 RGB inputs."""
    positive("batch", batch)
    yield Layer("conv1", Gemm(batch * 112**2, 3 * 7**2, 64))

    spatial, channels = 56, 64
    for stage, (width, blocks) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3)), start=1):
        for block in range(blocks):
            prefix = f"layer{stage}.{block}"
            stride = 2 if stage > 1 and block == 0 else 1
            next_spatial = spatial // stride
            output_channels = 4 * width
            yield Layer(f"{prefix}.conv1", Gemm(batch * spatial**2, channels, width))
            yield Layer(f"{prefix}.conv2", Gemm(batch * next_spatial**2, width * 9, width))
            yield Layer(f"{prefix}.conv3", Gemm(batch * next_spatial**2, width, output_channels))
            if block == 0:
                yield Layer(f"{prefix}.downsample.0", Gemm(batch * next_spatial**2, channels,
                                                          output_channels))
            spatial, channels = next_spatial, output_channels
    yield Layer("fc", Gemm(batch, channels, 1000))
