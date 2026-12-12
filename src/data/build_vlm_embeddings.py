"""
Build the per-texture VLM material-embedding cache (§22/§23, claude/whc2027_apt_relabeling_strategy.md).

Offline, run-once (per Tier/texture-set change) data-prep pipeline (§23.1):
  1. For every texture in the training pool + evaluation set (Tier B 90 + Tier A' 12 + Tier A 8 = 110
     textures total), find its ONE representative whole-texture image (not a patch) from
     `<tier_dir>/Texture Image/<id>_<name>.<ext>` (the same folder src/data/dataframe.py's
     build_tier_dataframe() ignores in favour of Patches/ - this script is the one consumer that wants
     the whole, un-patched image).
  2. Query Qwen2-VL --n_queries (default 3) times per texture with the confirmed material-naming
     prompt (§22.1, VLM_PROMPT below), using mild sampling (temperature ~0.2-0.3, §22.1 item 1) with a
     texture_id-derived deterministic seed (one sub-seed per query, so results are reproducible across
     runs/machines yet the --n_queries responses are not forced byte-identical).
  3. Encode each response with a FROZEN CLIP text encoder (512-dim projection, §22.1 item 3) and
     average the --n_queries embeddings into one per-texture vector (§23.1 item 3).
  4. Stability check (§22.1 "안정성 안전장치" / §23.1 item 4 / §23.5): mean pairwise cosine similarity
     among the raw per-response embeddings; texture ids below --stability_threshold (default 0.6) are
     flagged and logged, in the same console-line spirit as test/cv/cv_experiment.py's
     check_pk_wiring()/check_ranking_wiring() ("[VLM stability check] OK/WARN - ..."). This does NOT
     block training - an unstable-but-present texture still gets its (averaged) embedding; only a
     texture id ENTIRELY MISSING from the saved cache falls back to zeros at train time (see
     src/data/vlm_conditioning.py's VLMConditionWrapper).
  5. Save (§23.1 item 5/6):
       --out                        texture_id (str) -> averaged 512-dim torch.Tensor (torch.save)
       --out + '.responses.json'    raw VLM response texts + per-texture avg cosine similarity + the
                                     stability flag, for reproducibility / failure analysis

Usage (run on the GPU machine that has Qwen2-VL + CLIP available - NOT part of the CV/holdout
training loop itself; its only output consumer is src/data/vlm_conditioning.py's
load_vlm_embedding_cache(), used by test/cv/cv_experiment.py / test/holdout/holdout_eval.py via
--vlm_embeddings):

    python -m src.data.build_vlm_embeddings \
        --data_root data/trustworthy \
        --out output/vlm_embeddings/texture_vlm_embeddings.pt

Requires (not in requirements.txt - only this one offline script needs them, not the main
training/eval pipeline): `pip install transformers accelerate qwen-vl-utils pillow`, and a
transformers version recent enough to provide Qwen2VLForConditionalGeneration (see
https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct for the minimum version at the time of writing).
--max_textures lets you smoke-test the whole pipeline (model loads, prompt, CLIP encode, cache
format) on a handful of textures before committing to the full ~110-texture / --n_queries=3 run.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

# §22.1 original prompt (kept here for the record) used "cotton fabric" as one of its six few-shot
# example words. Revised 2026-12-12 after inspecting data/trustworthy/texture_vlm_embeddings.pt
# .responses.json: 23/110 textures (21%) - including A1 Silk, Q5_PolyesterSatin, Q3_Tissue,
# Q5_SmoothFabric, A4 Hemp, A5 Bath towel, A8 Exfoliating towel, none of which are cotton - were
# labelled "cotton fabric" verbatim, suggesting the model anchors on that literal example word when
# the close-up photo is ambiguous (macro shots lose the global sheen/drape/weave-scale cues that
# normally disambiguate fabric types, so "ambiguous" is common here). Fix: (1) drop "cotton fabric"
# from the few-shot list (replaced with "wool", a less likely default-of-last-resort) so the model
# has no single catch-all word to anchor on; (2) add one sentence telling the model these are extreme
# macro close-ups and to attend to fine cues (sheen, weave fineness, fiber type) rather than defaulting
# to the most generic-looking fabric category. Still mixes Hassan-range categories with a Tier A'
# category (silk) for the same open-vocabulary intent as before (§22.1). English, to match the CLIP
# text encoder's primarily-English contrastive-training corpus (§22.1).
VLM_PROMPT = (
    "You are a materials recognition assistant. Look at this close-up texture image and identify the "
    "material shown. These are extreme macro close-ups, so attend to fine cues - sheen, weave "
    "fineness, fiber type - rather than defaulting to the most generic-looking fabric category. "
    "Respond with ONLY a short material name, 1 to 3 common English words (e.g., silk, leather, "
    "sandpaper, rubber, wool, aluminum foil). Do not write a sentence, explanation, or punctuation - "
    "output exactly one material name and nothing else."
)

# Tier dirs this project uses (see claude/whc2027_apt_relabeling_strategy.md §4/§11): Tier A ids are
# "A1".."A8" (never cast to int - see src/data/dataframe.py build_tier_a_dataframe()), Tier B / Tier A'
# ids are plain integers written as strings ("1".."108", "101".."104" for the §11 new specimens).
TIER_DIRS = {"B": "Tier B", "A'": "Tier A'", "A": "Tier A"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Tier B's "Texture Image/<id>_<name>.<ext>" files were captured in the same round, with the same ids,
# as its Patches/ folder (verified: "1_Lined Wood1.jpg" <-> "1_Lined Wood1_patch_0000.png" - the prefix
# IS the official texture id used everywhere else in this project), so Tier B is parsed generically
# below (split on the first "_"). Tier A' and Tier A were photographed in LATER, separate rounds that
# used their own ad-hoc naming scheme for this one folder, which does NOT match the official id used by
# their own Patches/ folders or Tier *.csv - discovered 2026-12-09 when the generic parser below raised
# a false "duplicate id" error:
#   - Tier A' uses "Q<session>_<material>.<ext>", where "Q<n>" is NOT unique per texture - e.g.
#     "Q2_Hardboard.jpg" and "Q2_Sponge.jpg" are two different textures (official ids 10 and 71) that
#     happen to share the session code "Q2".
#   - Tier A uses "r<roughness>_<material>.<ext>", where "<roughness>" is a GT label value, not an id,
#     and one file's material token even differs in wording from its own Patches/ folder name (official
#     id "A5" / Patches name "Bath Towel", photo file "r40_bath(cotton)_towel.jpg").
# A naive id-from-filename-prefix parser (as used for Tier B) therefore either collides (Tier A') or
# would silently mislabel (Tier A) - so these two Tiers are mapped EXPLICITLY here, verified by hand
# against the actual files in data/trustworthy/{"Tier A'","Tier A"}/Texture Image/ on 2026-12-09. If a
# Tier is ever re-photographed or its files renamed, this map must be checked/updated by hand - do NOT
# "fix" a future mismatch by reintroducing automatic prefix/fuzzy parsing for these two Tiers.
TIER_A_PRIME_IMAGE_FILENAMES = {
    "10": "Q2_Hardboard.jpg",
    "24": "Q4_GlitterPaper.jpg",
    "26": "Q5_AluminumFoil.jpg",
    "28": "Q4_CottonFabric.jpg",
    "50": "Q3_Tissue.jpg",
    "56": "Q5_SmoothFabric.jpg",
    "71": "Q2_Sponge.jpg",
    "81": "Q1_Sandpaper (150).jpg",
    "101": "Q5_Leather.jpg",
    "102": "Q5_PolyesterSatin.jpg",
    "103": "Q5_Rubber.jpg",
    "104": "Q5_SiliconSkin.jpg",
}
TIER_A_IMAGE_FILENAMES = {
    "A1": "r3_silk.jpg",
    "A2": "r5_leather.jpg",
    "A3": "r20_felt.jpg",
    "A4": "r40_hemp.jpg",
    "A5": "r40_bath(cotton)_towel.jpg",
    "A6": "r75_sand_paper_#120.jpg",
    "A7": "r80_scrubber.jpg",
    "A8": "r87_exfoliating_towel.jpg",
}
TIER_IMAGE_OVERRIDES = {"A'": TIER_A_PRIME_IMAGE_FILENAMES, "A": TIER_A_IMAGE_FILENAMES}


def deterministic_seed(texture_id):
    """§23.1 item 2: a reproducible, texture_id-derived seed. Python's built-in hash() is salted per
    process (PYTHONHASHSEED) by default, which would make re-running this script later NOT reproduce
    the same sampling for the same texture - hashlib.sha256 is not salted, so this is stable across
    runs/machines."""
    h = hashlib.sha256(str(texture_id).encode("utf-8")).hexdigest()
    return int(h, 16) % (2 ** 31)


def find_representative_images(tier_root):
    """For every Tier (B, A', A), resolve `<tier_dir>/Texture Image/<...>.<ext>` (the whole, un-patched
    texture photo - distinct from Patches/Texture/<...>_patch_XXXX.png) to its official texture id, and
    return {texture_id (str): image_path (str)}, merged across the three Tiers (ids never collide
    across Tiers in this project's own numbering).

    Tier B is parsed generically (id = filename prefix up to the first "_"). Tier A' and Tier A use an
    explicit, hand-verified id->filename override (see TIER_IMAGE_OVERRIDES above) because their
    "Texture Image" filenames do NOT encode the official texture id - see the comment above
    TIER_A_PRIME_IMAGE_FILENAMES for why."""
    tier_root = Path(tier_root)
    out = {}
    for tier, dirname in TIER_DIRS.items():
        img_dir = tier_root / dirname / "Texture Image"
        if not img_dir.is_dir():
            raise FileNotFoundError(
                f"{img_dir} missing - expected the project's standard Tier layout "
                f"(<data_root>/'{dirname}'/'Texture Image'/<id>_<name>.<ext>)"
            )
        override = TIER_IMAGE_OVERRIDES.get(tier)
        if override is not None:
            for texture_id, fname in override.items():
                p = img_dir / fname
                if not p.is_file():
                    raise FileNotFoundError(
                        f"{p} missing - the hardcoded Tier {tier!r} id->filename map in "
                        f"build_vlm_embeddings.py (TIER_IMAGE_OVERRIDES) no longer matches the files "
                        f"on disk (renamed/moved/re-photographed?). Check the actual files under "
                        f"{img_dir} and update the map by hand."
                    )
                if texture_id in out:
                    raise ValueError(
                        f"texture id {texture_id!r} appears more than once (internal "
                        f"TIER_IMAGE_OVERRIDES bug - duplicate key across Tiers)"
                    )
                out[texture_id] = str(p)
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            texture_id = p.stem.split("_")[0]
            if texture_id in out:
                raise ValueError(
                    f"texture id {texture_id!r} appears in more than one Tier's Texture Image/ "
                    f"folder ({out[texture_id]!r} vs {str(p)!r}) - ids are expected to be unique "
                    f"across Tiers"
                )
            out[texture_id] = str(p)
    return out


def load_qwen2_vl(model_name, device):
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(model_name)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor


def load_clip_text_encoder(model_name, device):
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def query_qwen2_vl(model, processor, image_path, device, n_queries, temperature, seed_base):
    """Query Qwen2-VL n_queries times on one image with VLM_PROMPT, mild sampling (§22.1 item 1), and
    a deterministic per-query seed (seed_base + query_index, so the n_queries responses differ from
    each other but the whole run is reproducible)."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": VLM_PROMPT},
        ],
    }]
    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=[image], return_tensors="pt").to(device)

    responses = []
    for q in range(n_queries):
        torch.manual_seed(seed_base + q)
        with torch.no_grad():
            generated = model.generate(
                **inputs, max_new_tokens=16, do_sample=True, temperature=temperature, top_p=0.9,
            )
        gen_only = generated[:, inputs["input_ids"].shape[1]:]
        resp = processor.batch_decode(gen_only, skip_special_tokens=True)[0].strip()
        responses.append(resp)
    return responses


def encode_clip_texts(clip_model, clip_tokenizer, texts, device):
    """Frozen CLIP text encoder (§22.1/§23.1 item 3): one 512-dim embedding per input string. Raw
    get_text_features() projection output (not L2-normalised) - consistent with what the model's
    §23.2 vlm_proj = Linear(512, 32) layer is defined to consume.

    Some transformers versions have get_text_features() return the raw text-encoder ModelOutput
    (BaseModelOutputWithPooling: last_hidden_state/pooler_output, NOT yet projected to the 512-dim CLIP
    joint space) instead of the already-projected tensor that older/the "normal" API returns - observed
    2026-12-10 on transformers 4.57.6. Detect that case and apply the model's own text_projection head
    to pooler_output, so the result is always the real, projected CLIP text embedding either way (never
    silently falls back to the un-projected text-transformer output, which lives in a different space
    than what §23.2's vlm_proj = Linear(512, 32) layer was designed against)."""
    tok = clip_tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        feats = clip_model.get_text_features(**tok)
        if not torch.is_tensor(feats):
            pooled = getattr(feats, "pooler_output", None)
            if pooled is None:
                pooled = feats.last_hidden_state[:, 0, :]
            feats = clip_model.text_projection(pooled)
    return feats.float().cpu()


def pairwise_cosine_similarity(vectors):
    """Mean pairwise cosine similarity among a list of 1-D tensors (§22.1 stability check / §23.1 item
    4 / §23.5). len(vectors) < 2 -> 1.0 (trivially "stable", nothing to compare)."""
    if len(vectors) < 2:
        return 1.0
    sims = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sims.append(torch.nn.functional.cosine_similarity(
                vectors[i].unsqueeze(0), vectors[j].unsqueeze(0)
            ).item())
    return float(sum(sims) / len(sims))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/trustworthy",
                    help='Tier root, contains "Tier B", "Tier A\'", "Tier A" (§23.1 item 1)')
    ap.add_argument("--qwen_model", default="Qwen/Qwen2-VL-7B-Instruct", help="§22.1 confirmed model")
    ap.add_argument("--clip_model", default="openai/clip-vit-base-patch32",
                    help="512-dim text projection, matching §23.2's vlm_proj = Linear(512, 32)")
    ap.add_argument("--n_queries", type=int, default=3, help="§22.1/§23.1 item 2")
    ap.add_argument("--temperature", type=float, default=0.25, help="§22.1 item 1: mild sampling, ~0.2-0.3")
    ap.add_argument("--stability_threshold", type=float, default=0.6,
                    help="§22.1/§23.5: flag a texture below this mean pairwise cosine similarity")
    ap.add_argument("--out", default="output/vlm_embeddings/texture_vlm_embeddings.pt")
    ap.add_argument("--device", default=None, help="default: cuda if available else cpu")
    ap.add_argument("--max_textures", type=int, default=None,
                    help="smoke test only - process only the first N textures (sorted by id)")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    images = find_representative_images(args.data_root)
    # Sort numeric-looking ids before alphanumeric ones (Tier B/A' "1".."108" before Tier A "A1".."A8"),
    # purely for a stable/readable processing order - does not affect the resulting cache in any way.
    texture_ids = sorted(images, key=lambda t: (not t.isdigit(), int(t) if t.isdigit() else t))
    if args.max_textures:
        texture_ids = texture_ids[:args.max_textures]
    print(f"[data] {len(texture_ids)} textures found under {args.data_root} "
          f"(Tier B + Tier A' + Tier A, §23.1 item 1)")

    print(f"[model] loading Qwen2-VL: {args.qwen_model}")
    qwen_model, qwen_processor = load_qwen2_vl(args.qwen_model, device)

    print(f"[model] loading frozen CLIP text encoder: {args.clip_model}")
    clip_model, clip_tokenizer = load_clip_text_encoder(args.clip_model, device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cache = {}
    responses_log = {}
    unstable = []
    for i, tid in enumerate(texture_ids):
        image_path = images[tid]
        seed_base = deterministic_seed(tid)
        responses = query_qwen2_vl(
            qwen_model, qwen_processor, image_path, device,
            n_queries=args.n_queries, temperature=args.temperature, seed_base=seed_base,
        )
        vecs = encode_clip_texts(clip_model, clip_tokenizer, responses, device)  # [n_queries, 512]
        avg_sim = pairwise_cosine_similarity([vecs[k] for k in range(vecs.size(0))])
        stable = avg_sim >= args.stability_threshold
        if not stable:
            unstable.append(tid)
        embedding = vecs.mean(dim=0)  # §23.1 item 3: average the n_queries embeddings

        cache[tid] = embedding
        responses_log[tid] = dict(
            image_path=image_path, responses=responses, avg_cos_sim=avg_sim, stable=stable,
        )
        status = "OK" if stable else "WARN"
        print(f"[VLM stability check] {status} - texture_id={tid}, avg_cos_sim={avg_sim:.3f}, "
              f"responses={responses}", flush=True)

        if (i + 1) % 10 == 0 or (i + 1) == len(texture_ids):
            print(f"[progress] {i + 1}/{len(texture_ids)} textures done", flush=True)

    torch.save(cache, out_path)
    with open(str(out_path) + ".responses.json", "w", encoding="utf-8") as f:
        json.dump(responses_log, f, indent=2, ensure_ascii=False)

    print(f"[saved] embedding cache -> {out_path} ({len(cache)} textures)")
    print(f"[saved] raw responses / stability log -> {out_path}.responses.json")
    if unstable:
        print(f"[WARNING] {len(unstable)} texture(s) flagged unstable (avg_cos_sim < "
              f"{args.stability_threshold}): {unstable}")


if __name__ == "__main__":
    main()
