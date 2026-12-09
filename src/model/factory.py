from sklearn import linear_model
from sklearn.svm import SVR
from src.model.prediction.compared.cnn_1d.wassem import CNN1DWassem
from src.model.prediction.compared.cnn_1d.scirep import CNN1DScirep
from src.model.prediction.compared.ann import ANN
from src.model.prediction.compared.cnn_1d.simple import CNN1DSimple
from src.model.prediction.proposed.transformer.transformer_model_H import TransformerRegressor
from src.model.prediction.proposed.gated_mlp.gated_mlp_v1 import GatedFusionRegressor
from src.model.prediction.proposed.gated_mlp.gated_mlp_v2 import GatedFusionRegressorV2

# Every lambda accepts **kw (and ignores it) so create_model() can pass model-specific extra kwargs
# (currently only the transformer's §23 VLM-conditioning args: use_vlm_condition / vlm_embed_dim /
# vlm_proj_dim) through one uniform call signature, without every other model needing to know about them.
MODEL_REGISTRY = {
    "lr"            : lambda input_dim, device, **kw: linear_model.LinearRegression(),
    "svr"           : lambda input_dim, device, **kw: SVR(),
    "ann"           : lambda input_dim, device, **kw: ANN(input_dim=input_dim).to(device),
    "cnn_1d_scirep" : lambda input_dim, device, **kw: CNN1DScirep(feature_dim=input_dim).to(device),
    "cnn_1d_wassem" : lambda input_dim, device, **kw: CNN1DWassem(input_dim=input_dim).to(device),
    "transformer"   : lambda input_dim, device, **kw: TransformerRegressor(**kw).to(device),
    "cnn_1d_simple" : lambda input_dim, device, **kw: CNN1DSimple().to(device),
    "gated_mlp"     : lambda input_dim, device, **kw: GatedFusionRegressor(input_dim=input_dim).to(device),
    "gated_mlp_v2"  : lambda input_dim, device, **kw: GatedFusionRegressorV2(input_dim=input_dim).to(device),
}

def create_model(conf, input_dim, device=None, **kwargs):
    model_name = conf["model"]

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    return MODEL_REGISTRY[model_name](input_dim, device, **kwargs)
