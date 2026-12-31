import numpy as np
from checkpoint_io import load_weights


def read_weights(path):
    return load_weights(path, str(path) + ".npz")


def restore(model, weights):
    params = model.state_dict()
    missing = set(params) - set(weights)
    extra = set(weights) - set(params)
    for k in extra.copy():
        if k.endswith(".rotary.freqs") and np.array_equal(weights[k], weights["rotary.freqs"]):
            extra.remove(k)
    wrong = [
        (k, v.shape, params[k].shape)
        for k, v in weights.items()
        if k in params and list(v.shape) != list(params[k].shape)
    ]
    if missing or extra or wrong:
        raise ValueError((sorted(missing)[:6], sorted(extra)[:6], wrong[:4]))
    for k, v in params.items():
        v.assign(weights[k])
