"""
Classification-head variant of TransformerRegressor, for DTD pretraining (§19.1 of
whc2027_apt_relabeling_strategy.md).

Reuses every submodule of TransformerRegressor (LSFG, local transformer, local pooling,
window_features_projection, global transformer, CNN, global pooling) UNCHANGED -- only the
final MLP's last Linear(128, 1) is replaced with Linear(128, num_classes), and forward()
skips the bounded_output/sigmoid roughness-scaling step (meaningless for classification).

This is done by subclassing rather than copy-pasting the whole architecture, specifically
so that "backbone" here and in transformer_model_H.py can never silently drift apart --
any future architecture change to TransformerRegressor's backbone is picked up here for
free, and the only thing this file owns is the classification head + forward() override.

Checkpoint compatibility: calling .state_dict() on this class and filtering out keys
starting with "MLP." gives weights that load directly into a plain TransformerRegressor's
state_dict (same key names for everything else, since nothing but MLP was touched) --
see load_pretrained_backbone() in test/pretrain/pretrain_dtd.py, which does exactly that.
"""
import torch.nn as nn

from src.model.prediction.proposed.transformer.transformer_model_H import TransformerRegressor


class TransformerClassifier(TransformerRegressor):
    def __init__(self, num_classes, **kwargs):
        # bounded_output/output_scale are regression-only concerns; force them off so a
        # caller can't accidentally pass bounded_output=True and get a silently-ignored
        # sigmoid-scaling path that forward() below never calls anyway.
        kwargs["bounded_output"] = False
        super().__init__(**kwargs)

        self.num_classes = num_classes

        in_features = self.MLP[-1].in_features  # 128, read off the existing MLP rather
                                                  # than hardcoded, so this stays correct
                                                  # if TransformerRegressor's MLP width
                                                  # ever changes.
        # Replace only the final Linear(128, 1) -> Linear(128, num_classes). Everything
        # before it (Flatten, Linear((embed_dim//2)*3, 128), GELU, Dropout) is kept
        # exactly as TransformerRegressor built it, so the backbone's output distribution
        # entering this last layer is identical to what the regression head would see.
        self.MLP[-1] = nn.Linear(in_features, num_classes)
        nn.init.trunc_normal_(self.MLP[-1].weight, std=0.02)
        nn.init.zeros_(self.MLP[-1].bias)

    def forward(self, texture_image, height_map, normal_map):
        input_maps = self.build_input_maps(texture_image, height_map, normal_map)
        batch_size = input_maps.size(0)

        pixel_tokens, grid_h, grid_w = self.window_partitioning(input_maps)
        fused_pixel_tokens = self.learnable_softmax_fusion_gates(pixel_tokens)
        local_token_features = self.local_transformer(fused_pixel_tokens)
        window_features = self.local_pooling(local_token_features)
        window_descriptors = self.window_features_projection(window_features)
        window_descriptors = window_descriptors.reshape(
            batch_size, grid_h * grid_w, self.embed_dim,
        )
        spatial_feature_map = self.global_transformer(window_descriptors, grid_h, grid_w)
        x = self.CNN(spatial_feature_map)
        x = self.global_pooling(x)

        logits = self.MLP(x)  # [B, num_classes], no sigmoid/bounding -- plain logits
        return logits

    def backbone_state_dict(self):
        """state_dict with every 'MLP.*' key removed -- the part that should transfer to
        a freshly-constructed TransformerRegressor for fine-tuning (see §19.1)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("MLP.")}
