from Weights_Generation.common import load_tensor
from Weights_Generation.models.generator import WeightFlow


def load_generator(path, device):
    ckpt = load_tensor(path)
    model = WeightFlow(ckpt["config"], ckpt["text_dim"], ckpt["preprocessing"])
    model.field.load_state_dict(ckpt["ema"])
    return model.to(device).eval(), ckpt
