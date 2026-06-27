import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import SparseTensor


def _triple(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,) * 3


def sparse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = _triple(kernel_size)
    self.stride = _triple(stride)
    self.dilation = _triple(dilation)
    self.subm = all(s == 1 for s in self.stride) and padding is None
    self.padding = tuple(k // 2 for k in self.kernel_size) if self.subm else _triple(0 if padding is None else padding)

    kd, kh, kw = self.kernel_size
    self.weight = nn.Parameter(torch.empty((out_channels, kd, kh, kw, in_channels)))
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)

    init_weight = self.weight.permute(0, 4, 1, 2, 3)
    torch.nn.init.kaiming_uniform_(init_weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(init_weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)


def sparse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    dense = x.to_dense()
    weight = self.weight.permute(0, 4, 1, 2, 3).contiguous()
    out_dense = F.conv3d(dense, weight, self.bias, self.stride, self.padding, self.dilation)

    if self.subm:
        idx = [x.coords[:, 0], slice(None)] + list(x.coords[:, 1:].unbind(1))
        out_feats = out_dense[tuple(idx)]
        return x.replace(out_feats)

    mask = out_dense.abs().sum(dim=1) > 0
    coords = torch.argwhere(mask).to(dtype=torch.int32)
    if coords.numel() == 0:
        coords = torch.empty((0, 4), dtype=torch.int32, device=x.device)
        feats = torch.empty((0, self.out_channels), dtype=out_dense.dtype, device=x.device)
    else:
        feats = out_dense[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]
    return SparseTensor(feats, coords, shape=torch.Size([x.shape[0], self.out_channels]))


def sparse_inverse_conv3d_init(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, bias=True, indice_key=None):
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.kernel_size = _triple(kernel_size)
    self.stride = _triple(stride)
    self.dilation = _triple(dilation)
    kd, kh, kw = self.kernel_size
    self.weight = nn.Parameter(torch.empty((in_channels, kd, kh, kw, out_channels)))
    if bias:
        self.bias = nn.Parameter(torch.empty(out_channels))
    else:
        self.register_parameter("bias", None)

    init_weight = self.weight.permute(0, 4, 1, 2, 3)
    torch.nn.init.kaiming_uniform_(init_weight, a=math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(init_weight)
        if fan_in != 0:
            bound = 1 / math.sqrt(fan_in)
            torch.nn.init.uniform_(self.bias, -bound, bound)


def sparse_inverse_conv3d_forward(self, x: SparseTensor) -> SparseTensor:
    dense = x.to_dense()
    weight = self.weight.permute(0, 4, 1, 2, 3).contiguous()
    out_dense = F.conv_transpose3d(dense, weight, self.bias, self.stride, 0, 0, 1, self.dilation)
    mask = out_dense.abs().sum(dim=1) > 0
    coords = torch.argwhere(mask).to(dtype=torch.int32)
    if coords.numel() == 0:
        coords = torch.empty((0, 4), dtype=torch.int32, device=x.device)
        feats = torch.empty((0, self.out_channels), dtype=out_dense.dtype, device=x.device)
    else:
        feats = out_dense[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]
    return SparseTensor(feats, coords, shape=torch.Size([x.shape[0], self.out_channels]))
