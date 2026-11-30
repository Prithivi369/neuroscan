import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def attention_rollout(model, image_tensor):
    """Return one normalized spatial attention map for a (1, 3, H, W) input."""
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError("attention_rollout expects one image with shape (1, 3, H, W)")

    model.eval()
    classifier = model.classifier
    tokens = model.tokenizer(image_tensor)
    if tokens.shape[1] != classifier.sequence_length:
        raise ValueError(
            f"Tokenizer produced {tokens.shape[1]} tokens, but the checkpoint expects "
            f"{classifier.sequence_length}. Check the configured image size."
        )

    if classifier.positional_emb is not None:
        tokens = tokens + classifier.positional_emb
    hidden = classifier.dropout(tokens)

    token_count = hidden.shape[1]
    grid_size = math.isqrt(token_count)
    if grid_size * grid_size != token_count:
        raise ValueError(f"Expected a square token grid, received {token_count} tokens")
    joint = torch.eye(token_count, device=hidden.device, dtype=hidden.dtype)
    for block in classifier.blocks:
        normalized = block.pre_norm(hidden)
        batch, count, channels = normalized.shape
        attention = block.self_attn
        qkv = attention.qkv(normalized).reshape(
            batch, count, 3, attention.num_heads, channels // attention.num_heads
        ).permute(2, 0, 3, 1, 4)
        query, key = qkv[0], qkv[1]
        weights = ((query @ key.transpose(-2, -1)) * attention.scale).softmax(dim=-1)
        weights = weights.mean(dim=1)[0]

        # Account for the residual path, then compose the layer-to-layer flow.
        weights = weights + torch.eye(count, device=weights.device, dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        joint = weights @ joint

        # Match the encoder block's normal inference computation.
        hidden = block(hidden)

    hidden = classifier.norm(hidden)
    pool_weights = classifier.attention_pool(hidden).softmax(dim=1)[0, :, 0]
    relevance = pool_weights @ joint
    relevance = relevance.reshape(1, 1, grid_size, grid_size)
    relevance = F.interpolate(
        relevance, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0]
    relevance = relevance - relevance.min()
    relevance = relevance / relevance.max().clamp_min(1e-12)
    return relevance.cpu().numpy()
