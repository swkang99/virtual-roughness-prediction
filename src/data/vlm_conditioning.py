"""
VLM-conditioning dataset glue (§22/§23, claude/whc2027_apt_relabeling_strategy.md).

The actual VLM (Qwen2-VL) querying + CLIP text encoding + caching pipeline that PRODUCES the
per-texture embedding cache this module reads lives in src/data/build_vlm_embeddings.py (§23.1) -
run once, offline, per texture, before any of this is used. This module only consumes that cache at
train/eval time:

    texture_id (int, matching the project's existing `all_df.texture` ids) -> 512-dim torch.Tensor
    (a frozen CLIP text-encoder embedding, averaged over 3 VLM material-name responses for that
    texture - see build_vlm_embeddings.py's docstring for the exact pipeline).

Usage (test/cv/cv_experiment.py / test/holdout/holdout_eval.py, both via --vlm_embeddings PATH):
    cache = load_vlm_embedding_cache(path)
    ds = VLMConditionWrapper(ds, texture_ids_aligned_with_ds, cache)
    # ds now yields (texture, height, normal, vlm_embedding, y) instead of (texture, height, normal, y)
"""
import numpy as np
import torch


def load_vlm_embedding_cache(path, expected_dim=512):
    """
    Load the texture_id -> embedding lookup table saved by build_vlm_embeddings.py.

    Accepts either of the two formats that script can write:
      - a dict of {texture_id (int or str) -> 1-D array/tensor of length expected_dim}, OR
      - a dict with an 'embeddings' sub-dict in that same shape (the richer on-disk format that
        also carries raw VLM responses / stability flags alongside the embeddings - see
        build_vlm_embeddings.py's save_cache()).

    Keys are normalised to str(key) rather than int(key): texture ids are NOT uniformly numeric
    across Tiers - Tier B / Tier A' ids are plain integers ("1", "81", "101", ...) but Tier A ids are
    "A1".."A8" (see src/data/dataframe.py's build_tier_a_dataframe()/build_tier_dataframe(), and
    all_df.texture / all_df_a.texture in test/cv/cv_experiment.py - the former is cast to int, the
    latter deliberately is not). Looking keys up by str() on both the write side (here) and the read
    side (VLMConditionWrapper below) means one cache file transparently covers both kinds of id.

    Returns: dict[str, torch.Tensor] (tensor is float32, shape (expected_dim,), detached/CPU).
    Raises ValueError if any vector's length != expected_dim (a silent dimension mismatch here
    would otherwise surface much later as a confusing Linear() shape error deep inside the model).
    """
    raw = torch.load(path, map_location="cpu")

    if isinstance(raw, dict) and "embeddings" in raw and isinstance(raw["embeddings"], dict):
        raw = raw["embeddings"]

    if not isinstance(raw, dict) or not raw:
        raise ValueError(
            f"{path} does not look like a VLM embedding cache (expected a non-empty dict of "
            f"texture_id -> vector, optionally wrapped under an 'embeddings' key)."
        )

    cache = {}
    for key, vec in raw.items():
        tid = str(key)
        t = vec if torch.is_tensor(vec) else torch.as_tensor(np.asarray(vec), dtype=torch.float32)
        t = t.float().reshape(-1)
        if t.numel() != expected_dim:
            raise ValueError(
                f"{path}: texture {tid!r} embedding has {t.numel()} dims, expected {expected_dim} "
                f"(CLIP text-encoder output dim, §23.1) - cache may have been built with a "
                f"different CLIP model/config than the one this run expects."
            )
        cache[tid] = t
    return cache


class VLMConditionWrapper(torch.utils.data.Dataset):
    """
    Wrap a (texture, height, normal, y)-returning dataset so each item ALSO carries its texture's
    512-dim VLM/CLIP material-embedding vector, inserted right before the target:
        (texture, height, normal, y)  ->  (texture, height, normal, vlm_embedding, y)

    `texture_ids` must be aligned index-for-index with `subset` (the same convention already used by
    src/data/samplers.py's TextureGroupedBatchSampler and test/cv/cv_experiment.py's TierWeighted -
    e.g. all_df.texture.values[i_tr], matching NormalizedSubset(base, i_tr, ...)'s index order).

    Applied AFTER any InputAblation/ColumnMinMax wrapping (which assume the original 4-tuple /
    2-tuple shapes) and BEFORE TierWeighted (which is already generic over tuple length - it just
    appends weight/texture_id to whatever tuple it is given, so wrapping order TierWeighted(
    VLMConditionWrapper(...)) works with no changes to TierWeighted itself).

    A texture id missing from the cache falls back to a zero vector (and is counted in
    `self.missing_texture_ids`, logged once at construction time) rather than raising - this can only
    happen if build_vlm_embeddings.py's run did not cover every texture actually used by a given CV
    fold/Tier, which would be a data-prep bug worth surfacing loudly but should not crash a long
    training run outright.
    """

    def __init__(self, subset, texture_ids, cache, embed_dim=512):
        self.subset = subset
        self.texture_ids = np.asarray(texture_ids)
        self.cache = cache
        self.embed_dim = embed_dim
        if hasattr(subset, "_y"):
            self._y = subset._y

        uniq = np.unique(self.texture_ids)
        missing = [str(t) for t in uniq if str(t) not in cache]
        self.missing_texture_ids = missing
        if missing:
            print(
                f"[VLM conditioning] WARNING: {len(missing)}/{len(uniq)} texture ids in this split "
                f"have no cached VLM embedding and will fall back to an all-zero vector: {missing}. "
                f"This usually means build_vlm_embeddings.py was not (re-)run after a Tier/texture-"
                f"set change - the cache should cover every texture in Tier B + Tier A' + Tier A "
                f"(§23.1).",
                flush=True,
            )

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        sample = self.subset[i]
        if not isinstance(sample, (tuple, list)):
            sample = (sample,)
        *features, target = sample
        tid = str(self.texture_ids[i])
        vec = self.cache.get(tid)
        vec = vec.clone() if vec is not None else torch.zeros(self.embed_dim, dtype=torch.float32)
        return (*features, vec, target)
