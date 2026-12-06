"""Read the source checkpoints shared by baseline training and evaluation."""
import torch


def read_state(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = state.get('model', state.get('state_dict', state))
    return {key.removeprefix('module.'): value for key, value in state.items()}


def load_source(model, path):
    model.load_state_dict(read_state(path), strict=True)
