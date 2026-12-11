"""Shared positional frequency basis for visual and action tokens."""

import torch


def shared_rope(video_expert, time, row, col):
    """Use the pretrained video's actual temporal/height/width frequency bases."""
    coordinates = torch.broadcast_tensors(time, row, col)
    parts = []
    for coordinate, basis in zip(coordinates, video_expert.freqs):
        frequency = torch.angle(basis[1]).to(coordinate.device)
        phase = coordinate.to(frequency.dtype).unsqueeze(-1) * frequency
        parts.append(torch.polar(torch.ones_like(phase), phase))
    return torch.cat(parts, dim=-1).unsqueeze(-2)
