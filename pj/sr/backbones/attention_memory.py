"""Evaluate independent attention windows in batches without image tiling."""
import torch


def window_batched_attention(q, k, v, bias, window_batch_size):
    outputs = []
    for start in range(0, q.shape[0], window_batch_size):
        end = start + window_batch_size
        attention = q[start:end] @ k[start:end].transpose(-2, -1)
        attention = (attention + bias.unsqueeze(0)).softmax(dim=-1)
        outputs.append(attention @ v[start:end])
    return torch.cat(outputs, dim=0)
