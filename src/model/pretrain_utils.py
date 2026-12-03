"""
Shared helper for loading a DTD-pretrained backbone checkpoint (§19.1,
whc2027_apt_relabeling_strategy.md) into a freshly-constructed TransformerRegressor,
used by both test/cv/cv_experiment.py (--pretrained_ckpt, one load per CV fold) and
test/holdout/holdout_eval.py (--pretrained_ckpt, one load for the full-pool model).

Kept as a single shared function (rather than duplicating the load call in both scripts)
so the "only MLP.* may be missing, nothing may be unexpected" safety check is enforced
identically everywhere a pretrained checkpoint is used.
"""
import torch


def load_pretrained_backbone(model, ckpt_path, device=None):
    """
    model: a freshly-constructed TransformerRegressor (or TransformerClassifier) instance.
    ckpt_path: path saved by test/pretrain/pretrain_dtd.py (TransformerClassifier.backbone_state_dict()
               output -- every key except 'MLP.*').

    Loads in place (returns the same model object). Raises RuntimeError if the checkpoint
    doesn't cleanly match the model's backbone, rather than silently loading a partial/
    mismatched state_dict -- a pretraining run is expensive enough that a silent
    architecture-mismatch bug here would be a worse outcome than a loud failure.
    """
    state = torch.load(ckpt_path, map_location=device or "cpu")

    unexpected_in_ckpt = [k for k in state.keys() if k.startswith("MLP.")]
    if unexpected_in_ckpt:
        raise RuntimeError(
            f"--pretrained_ckpt {ckpt_path} contains MLP.* keys ({unexpected_in_ckpt[:3]}...) -- "
            f"this looks like a full classifier checkpoint (<out>.full.pt), not the backbone-only "
            f"checkpoint pretrain_dtd.py saves at <out>. Pass the backbone-only path instead."
        )

    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith("MLP.")]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"--pretrained_ckpt {ckpt_path} does not match this model's backbone.\n"
            f"  unexpected keys (in checkpoint, not in model): {unexpected}\n"
            f"  missing non-MLP keys (in model, not in checkpoint): {bad_missing}\n"
            f"This usually means the checkpoint was trained with different model hyperparameters "
            f"(image_size/embed_dim/depth/window_size) than the ones being used now."
        )

    n_loaded = len(state)
    print(f"[pretrained backbone] loaded {n_loaded} tensors from {ckpt_path} "
          f"(MLP head left at its fresh random init: {[k for k in missing]})")
    return model
