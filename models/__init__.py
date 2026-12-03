from .base01 import BaseModel_01
from .base02 import BaseModel_02
from .base03 import BaseModel_03


MODEL_REGISTRY = {
    "base01": BaseModel_01,
    "base02": BaseModel_02,
    "base03": BaseModel_03,

}


def build_model(config):
    model_name = config["model"]["name"]
    in_channels = config["dataset"]["in_channels"]
    out_channels = config["dataset"]["out_channels"]
    model_class = MODEL_REGISTRY[model_name]
    kwargs = {"in_channels": in_channels, "out_channels": out_channels}

    return model_class(**kwargs)
