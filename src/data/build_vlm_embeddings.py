"""
Build the per-texture VLM embedding cache (§22/§23, claude/whc2027_apt_relabeling_strategy.md).

NOTE (2026-12-12, v3): §22's original narrative described this as a "material-category classifier"
(Qwen2-VL names the material, CLIP encodes the name). v1/v2 showed that framing doesn't survive
contact with the data - these are extreme macro close-ups with no global disambiguating cues, so a
forced single-word material name collapses into a few generic buckets no matter how the prompt's
wording is tuned (see the long comment above VLM_PROMPT for the v1->v2->v3 diagnosis). v3 reframes the
task: Qwen2-VL now describes continuous surface ATTRIBUTES (gloss / fiber-vs-solid-vs-granular /
regularity / apparent compliance) via a short observe-then-describe (CoT) prompt, and CLIP encodes
that attribute sentence instead of a material name. §22's text should be updated to match once this
is confirmed working - the validated embedding is what defines the narrative now, not the reverse.
This does not affect §19's real-time budget either way: VLM inference still happens only once per
texture, offline, during data prep - never inside the per-patch forward pass.

Offline, run-once (per Tier/texture-set change) data-prep pipeline (§23.1):
  1. For every texture in the training pool + evaluation set (Tier B 90 + Tier A' 12 + Tier A 8 = 110
     textures total), find its ONE representative whole-texture image (not a patch) from
     `<tier_dir>/Texture Image/<id>_<name>.<ext>` (the same folder src/data/dataframe.py's
     build_tier_dataframe() ignores in favour of Patches/ - this script is the one consumer that wants
     the whole, un-patched image).
  2. Query Qwen2-VL --n_queries (default 1 as of v4 - was 3 in §22.1/v1-v3, see the "Separately:"
     paragraph in the VLM_PROMPT comment for why) times per texture with the current prompt
     (VLM_PROMPT below - v4: a two-line "Observation: .../Description: ..." attribute-description
     prompt with a compliance-specific evidence checklist; see its comment for the full v1-v4
     history), greedy decoding by default (--do_sample restores §22.1's original mild-sampling
     behaviour), with a texture_id-derived deterministic seed (one sub-seed per query - a no-op under
     greedy decoding, relevant again if --do_sample is used). Each raw response is parsed
     (parse_structured_response) into its Observation/Description parts.
  3. Encode each response's Description text with a FROZEN CLIP text encoder (512-dim projection,
     §22.1 item 3). With --n_queries 1 (default) this is just that one embedding; with --n_queries > 1
     (requires --do_sample to produce genuinely different samples) the --n_queries embeddings are
     averaged into one per-texture vector (§23.1 item 3).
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

# §22.1 original prompt (kept here for the record) asked for a single material NAME and used "cotton
# fabric" as one of its six few-shot example words. A 2026-12-12 revision ("v2") dropped that one word
# (replaced with "wool") and added a "attend to fine cues" sentence, hoping to fix a 23/110 (21%)
# "cotton fabric" over-representation (A1 Silk, Q5_PolyesterSatin, Q3_Tissue, Q5_SmoothFabric, A4 Hemp,
# A5 Bath towel, A8 Exfoliating towel - none of which are cotton). Inspecting v2's responses showed
# this was cosmetic: 18/23 of those textures simply changed "cotton fabric" -> "cotton" (same
# underlying bucket, shorter word), A1 Silk was STILL "cotton", and one previously-CORRECT answer
# regressed (A2 Leather: "leather" -> "microfiber"). Root cause, confirmed by looking at the actual
# r3_silk.jpg / Q5_Rubber.jpg images: these are extreme, flat-lit macro close-ups that lose the GLOBAL
# cues (sheen quality, drape, elastic give, weave scale) that normally disambiguate materials - the
# model is really matching *local texture statistics* (matte/glossy, fine-grained/coarse, fibrous/
# smooth) and several materially-different things share those statistics at this zoom level (rubber
# vs. painted metal - both can look smooth+glossy; sponge vs. sandpaper - both look granular; felt vs.
# paper - both look flat+matte; silk vs. cotton - both look fine-fibrous). A single forced-choice
# material NAME can't express "I'm not sure which of these two it is, but here's what I actually see,"
# so word-swapping the prompt's examples/wording (v1->v2) hit a ceiling.
#
# v3 reframed the task instead of re-wording it (§22 narrative updated to match - "VLM as
# material-category classifier" -> "VLM as macro-texture attribute describer"; the offline-only,
# cached-once-per-texture computation and embed_dim=64 real-time budget from §19 are unaffected
# either way, since the VLM never runs inside the per-patch forward pass):
#   1. CoT ("Observation" step): the model must first state what it actually SEES before concluding
#      anything - forces attention to pixel evidence instead of jumping straight to a label.
#   2. Contrastive pairs: confusions observed in v1/v2 (rubber<->painted metal, sponge<->sandpaper,
#      felt<->paper, silk<->cotton) given as disambiguation hints.
#   3. No material name at all ("Description" step): continuous surface ATTRIBUTES (surface type /
#      gloss / regularity / apparent compliance) instead of a discrete material word.
#
# Inspecting the full 110-texture v3 run surfaced two NEW problems that v4 (this revision) targets:
#   A. 6 textures with completely different ground truth (12 Styrofoam, 13 Textured Cloth1,
#      17/18 Smooth Paper2/3, 69 Hard Cover, 72 Sponge2) got the exact same generic sentence ("fine,
#      matte, granular texture with no visible pattern or compliance") - a "give up and say something
#      vague" failure mode that carries zero discriminative signal for those textures.
#   B. More seriously: several genuinely soft/elastic textures were called "rigid" (A1 Silk, 103
#      Rubber, 71 Sponge) - i.e. removing the material-name axis didn't remove the underlying
#      confusion, it just resurfaced on the COMPLIANCE axis instead, using the same shaky evidence
#      (matte+fine-grained macro appearance, which many soft materials also have). Compliance is
#      arguably the single most haptically-relevant attribute for a roughness/texture study, so this
#      is at least as damaging as the v1/v2 material-name errors it replaced.
# v4 fixes: (A) an explicit instruction to never give a fully generic description and to always
# include one concrete visual detail unique to the image; (B) a compliance-specific checklist asking
# for CONCRETE visual evidence (rounded edges / wrinkles / uneven micro-shadows -> soft-compressible;
# sharp edges / hard reflective highlights -> rigid) instead of inferring compliance from overall
# matte/fine-grained appearance alone, with an explicit "ambiguous" escape hatch instead of defaulting
# to "rigid" when the evidence is unclear.
#
# Separately: the v1/v2/v3 multi-query (--n_queries 3) + temperature-raise experiments (0.25 -> 0.8)
# showed response diversity across queries stays near-zero regardless of prompt content or temperature
# in that range (97-110/110 textures returned byte-identical responses even at temperature=0.8) - the
# model's top-token probability for this templated task is apparently too close to 1 for that
# temperature range to meaningfully flatten. Averaging 3 near-identical samples added 3x compute for
# no real averaging benefit, so §22.1's "n_queries=3 + mild sampling" design is dropped as of v4:
# --n_queries now defaults to 1, and decoding defaults to greedy (--do_sample not set) rather than
# temperature sampling, since there is no longer a second sample to usefully differ from. Passing
# --do_sample --n_queries 3 still works if this needs revisiting later.
VLM_PROMPT = (
    "You are analyzing an extreme macro close-up photo of a textured surface, for the purpose of "
    "describing haptic-relevant visual properties - not for naming the material.\n\n"
    "Step 1 - Observe: note the surface's key visual cues (gloss level, fiber/weave visibility, "
    "grain/particle size, pattern regularity, any visible compression or elastic deformation). "
    "Surfaces that look superficially similar at this macro scale can differ in these cues - for "
    "example: rubber (matte, elastic-looking, slight give) vs. painted metal or hard plastic (hard, "
    "uniform gloss, no give); sponge (irregular open pores, soft-looking) vs. sandpaper (uniform hard "
    "grit, rigid-looking); felt (fine matted fiber, fuzzy) vs. paper (flat, no fiber texture, crisp); "
    "silk (fine smooth sheen, flowing) vs. cotton (matte, looser weave, no sheen).\n\n"
    "For apparent compliance specifically, look for CONCRETE visual evidence rather than guessing from "
    "overall matte or fine-grained appearance alone - many soft materials (silk, rubber, sponge, felt) "
    "also look matte or fine-grained at this zoom level. Rounded (not sharp) edges at pores/ridges, "
    "visible wrinkles, creases, or sag, or uneven micro-shadows suggest soft-compressible or elastic. "
    "Sharp crisp edges, hard reflective highlights, or a perfectly flat/glass-like sheen with zero "
    "texture give suggest rigid. If you cannot find clear evidence either way, say the compliance "
    "looks ambiguous rather than defaulting to rigid.\n\n"
    "Always include at least one concrete visual detail specific to THIS image (an actual color, "
    "pattern shape, or texture scale you see). Never give a fully generic description that would "
    "apply equally well to many different, unrelated surfaces.\n\n"
    "Step 2 - Describe: based on your observation, describe the surface in ONE sentence using these "
    "dimensions - surface type (fibrous / rigid-solid / granular-particulate / smooth-film), gloss "
    "(matte / semi-gloss / glossy), regularity (regular repeating pattern / irregular pattern), "
    "apparent compliance (rigid / soft-compressible / elastic / ambiguous). Do not guess or name a "
    "material.\n\n"
    "Output EXACTLY this format, two lines, nothing else:\n"
    "Observation: <short phrase from Step 1, including the one concrete image-specific detail>\n"
    "Description: <one sentence from Step 2, no material name>"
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


def query_qwen2_vl(model, processor, image_path, device, n_queries, temperature, seed_base,
                    max_new_tokens=16, do_sample=False):
    """Query Qwen2-VL n_queries times on one image with VLM_PROMPT, using a deterministic per-query
    seed (seed_base + query_index, so results are reproducible across runs/machines).

    v4: do_sample defaults to False (greedy decoding) - §22.1's original "mild sampling + average
    n_queries samples" design is dropped (see the VLM_PROMPT comment's "Separately:" paragraph): v1/v2/
    v3 all showed near-zero response diversity across queries even at temperature=0.8, so sampling
    bought no real averaging benefit, only extra compute and an extra (reproducible, but still
    unnecessary) source of variance. --n_queries defaults to 1 accordingly; passing --do_sample
    restores the old sampling behaviour if this needs revisiting.

    max_new_tokens default (16) matches the original single-word-name prompt; the current two-line
    "Observation: .../Description: ..." prompt needs more room (the caller passes a larger value,
    see --max_new_tokens) or it gets truncated mid-sentence."""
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
        torch.manual_seed(seed_base + q)  # harmless no-op under greedy decoding; kept for when
                                           # --do_sample is used instead, so behaviour stays reproducible
        with torch.no_grad():
            if do_sample:
                generated = model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                    top_p=0.9,
                )
            else:
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen_only = generated[:, inputs["input_ids"].shape[1]:]
        resp = processor.batch_decode(gen_only, skip_special_tokens=True)[0].strip()
        responses.append(resp)
    return responses


def parse_structured_response(raw):
    """Parse a v3 'Observation: .../Description: ...' response (see VLM_PROMPT comment) into
    (observation, description). The Description text - not the raw response - is what gets
    CLIP-encoded (see main()); Observation is kept only in the .responses.json log for failure
    analysis / reproducibility.

    Soft fallback, not a hard failure: if the model doesn't follow the two-line format (truncation,
    a stray preamble, etc.), description falls back to the whole raw response text, so a malformed
    reply still yields a usable (if noisier) embedding instead of crashing the run. parsed_ok reports
    which case happened, so a later audit can see how often the format was actually followed."""
    observation = None
    description = None
    for line in raw.splitlines():
        line = line.strip()
        low = line.lower()
        if low.startswith("observation:") and observation is None:
            observation = line.split(":", 1)[1].strip()
        elif low.startswith("description:") and description is None:
            description = line.split(":", 1)[1].strip()
    parsed_ok = description is not None
    if not parsed_ok:
        description = raw.strip()
    return observation, description, parsed_ok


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
    ap.add_argument("--n_queries", type=int, default=1,
                    help="v4 default: 1 (was 3 in §22.1/v1-v3) - multi-query averaging dropped, see "
                         "the VLM_PROMPT comment's 'Separately:' paragraph. Pass 3 + --do_sample to "
                         "restore the old behaviour.")
    ap.add_argument("--temperature", type=float, default=0.25,
                    help="only used when --do_sample is passed; §22.1 item 1's original mild-sampling "
                         "value (~0.2-0.3), kept as the default for that case")
    ap.add_argument("--do_sample", action="store_true",
                    help="v4 default: off (greedy decoding) - see VLM_PROMPT comment. Pass this flag "
                         "to restore §22.1's original temperature-sampling behaviour.")
    ap.add_argument("--max_new_tokens", type=int, default=130,
                    help="the v3+ prompt asks for a 2-line Observation/Description response, not a "
                         "single word - 16 (the v1/v2 default) truncates it; v4's longer, more "
                         "detail-demanding prompt needs a bit more room than v3's 100")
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
            max_new_tokens=args.max_new_tokens, do_sample=args.do_sample,
        )
        parsed = [parse_structured_response(r) for r in responses]  # [(obs, desc, parsed_ok), ...]
        observations = [p[0] for p in parsed]
        descriptions = [p[1] for p in parsed]
        parsed_ok_flags = [p[2] for p in parsed]

        # v3: CLIP-encode the Description text (continuous surface attributes), NOT the raw
        # response and NOT a material name - see the VLM_PROMPT comment for why.
        vecs = encode_clip_texts(clip_model, clip_tokenizer, descriptions, device)  # [n_queries, 512]
        avg_sim = pairwise_cosine_similarity([vecs[k] for k in range(vecs.size(0))])
        stable = avg_sim >= args.stability_threshold
        if not stable:
            unstable.append(tid)
        embedding = vecs.mean(dim=0)  # §23.1 item 3: average the n_queries embeddings

        cache[tid] = embedding
        responses_log[tid] = dict(
            image_path=image_path, responses=responses, observations=observations,
            descriptions=descriptions, parsed_ok=parsed_ok_flags, avg_cos_sim=avg_sim, stable=stable,
        )
        status = "OK" if stable else "WARN"
        n_unparsed = sum(1 for ok in parsed_ok_flags if not ok)
        unparsed_note = f", UNPARSED={n_unparsed}/{len(parsed_ok_flags)}" if n_unparsed else ""
        print(f"[VLM stability check] {status} - texture_id={tid}, avg_cos_sim={avg_sim:.3f}"
              f"{unparsed_note}, descriptions={descriptions}", flush=True)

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
