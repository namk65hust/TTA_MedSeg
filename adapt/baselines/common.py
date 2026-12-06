from copy import deepcopy

import torch


def copy_model_and_optimizer(model, optimizer):
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    with torch.no_grad():
        model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
