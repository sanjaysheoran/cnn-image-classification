import torch
from src.utils.device import get_device

device = get_device()

x = torch.randn(1000, 1000).to(device)

y = torch.matmul(x, x)

print("Tensor device:", x.device)
print("Result shape:", y.shape)