"""
Stage 3 holdout evaluation (see claude/whc2027_apt_relabeling_strategy.md, PPT 261109_Real-Time_Roughness_
Prediction_in_VR.pptx slide 5; design changed 2026-12-13, see claude/whc2027_vlm_conditioning_track.md
"Tier A as model-selection validation set" decision).

**Design change (2026-12-13)**: Tier A (8 native APT textures) is no longer a true held-out
generalization test. The VLM-conditioning track (v1-v4) failed to close the Tier A domain gap (v4
showed a severe regression - see whc2027_vlm_conditioning_track.md), and the team decided that, given
realistic constraints, the paper's remaining viable path is a single FIXED split: train on the full
Tier B + Tier A' pool (98 textures), and use Tier A directly as the validation set for model
selection (early stopping via --select/--patience, same mechanism as test/cv/cv_experiment.py's
train_torch(), reused here unchanged). This sacrifices the generalization claim - Tier A no longer
measures held-out accuracy, only how well the architecture can be driven to fit these 8 target
textures when the training loop is allowed to watch them - but it directly targets what the team
has defined as the publishable goal: a plausible per-texture prediction plot for the 8 Tier A
textures. This must be stated plainly wherever these results are reported.

Because an 8-texture (512-patch) validation set is noisy (the VLM-track analysis found best_epoch
swinging from 1 to 199 under a similar small-validation-set early-stopping regime), a single run of
this script is not reliable on its own. Run it --repeat 0..9 (10 repeats, fixed split, seed = repeat
unless --seed is given explicitly) for every model, then aggregate the 10 per-texture predictions per
model with test/holdout/holdout_aggregate.py (mean +/- SD per texture, descriptive only - see that
script's docstring for why formal significance testing is no longer principled under this design).

Usage (from repository root), typically via run/run_holdout.sh which loops over every model x repeat:
    python -m test.holdout.holdout_eval --model transformer --loss l1 --cosine --lr 3e-4 --aug \\
        --lambda_ratio 27 --select val_tex_mae --patience 40 --pretrained_ckpt output/pretrain_dtd/backbone_dtd.pt \\
        --repeat 0
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.dataframe import build_tier_a_dataframe
from src.data.dataset import NormalizedSubset, dataset_to_numpy
from src.data.factory import MODEL_DATASET_TYPE
from src.data.vlm_conditioning import load_vlm_embedding_cache, VLMConditionWrapper
from src.model.factory import create_model
from src.model.pretrain_utils import load_pretrained_backbone
from src.trainer import is_torch_model
from src.model.feature.feature_extractor import GLCM_SLICE
from test.cv.cv_experiment import (
    ColumnMinMax, build_train_pool_dataframes, build_concat_base, base_features,
    set_seed, predict, metrics, train_torch,
)
# NOTE: --lds/--group_batch/--agg_alpha/--var_beta/--rank_gamma CLI flags below are still accepted and
# validated (train_torch(), imported above, handles them internally exactly as it does for CV folds) -
# their own helper functions (dihedral_aug, lds_weights, aggregation_var_loss, ranking_loss, etc.) are
# no longer imported directly here since train_full() (this module's old, no-validation training loop)
# was removed in favour of reusing train_torch() wholesale (see module docstring, 2026-12-13).

# build_tier_a_dataframe() moved to src/data/dataframe.py (2026-11-25, strategy doc §18.1) so
# test/cv/cv_experiment.py's --eval_tier_a (role 1: CV-fold-reuse Tier A evaluation) can share this
# "load Tier A" logic with this module's own role-2 (single full-pool model) evaluation, instead of
# duplicating it.

# NOTE (2026-12-13 design change, see module docstring): training now goes through
# test/cv/cv_experiment.py's train_torch() directly, with Tier A (ds_te) passed in as the
# validation set - this is the same early-stopping machinery the CV protocol already uses
# (--select/--patience), just pointed at Tier A instead of an internal CV fold. The old train_full()
# (fixed-epoch, no validation, final-epoch weights) is removed - there is no longer a "no validation
# split" mode in this script.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='transformer')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch_size', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--weight_decay', type=float, default=None)
    ap.add_argument('--loss', choices=['mse', 'huber', 'l1', 'ccc', 'mse_ccc'], default='l1')
    ap.add_argument('--lds', action='store_true')
    ap.add_argument('--group_batch', action='store_true', help='see test/cv/cv_experiment.py / src/data/samplers.py')
    ap.add_argument('--group_P', type=int, default=8)
    ap.add_argument('--group_K', type=int, default=7)
    ap.add_argument('--agg_alpha', type=float, default=0.0,
                    help='texture-level aggregation loss weight (requires --group_batch) - see '
                         'test/cv/cv_experiment.py aggregation_var_loss(). 0 = off (default)')
    ap.add_argument('--var_beta', type=float, default=0.0,
                    help='anti-variance-collapse regularisation weight (requires --group_batch). '
                         '0 = off (default)')
    ap.add_argument('--var_margin', type=float, default=0.02,
                    help='--var_beta: target floor for the in-batch per-texture prediction std, on the '
                         'fold-normalised [0,1] target scale')
    ap.add_argument('--rank_gamma', type=float, default=0.0,
                    help='pairwise ranking auxiliary loss weight (requires --group_batch) - see '
                         'test/cv/cv_experiment.py ranking_loss(). 0 = off (default)')
    ap.add_argument('--rank_margin', type=float, default=0.05,
                    help='--rank_gamma: required separation (fold-normalised [0,1] scale) between two '
                         'correctly-ordered textures before the hinge is 0')
    ap.add_argument('--aug', action='store_true', help='image models only (transformer, cnn_1d_simple)')
    ap.add_argument('--cosine', action='store_true')
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--amp', action='store_true', help='mixed precision on CUDA')
    ap.add_argument('--lambda_ratio', type=float, default=16.0,
                    help="lambda_A':lambda_B tier loss-weight ratio. Per §12, only the transformer (Ours) "
                         "uses the value picked by run/run_cv.sh's lambda_sweep stage (locked at 27 - see "
                         "strategy doc §17); every baseline model uses 1 (uniform - Tier A' upweighting is "
                         "Ours' own device, not part of any baseline's original method). "
                         "run/run_holdout.sh passes the correct value per model automatically.")
    ap.add_argument('--select', choices=['val_rmse', 'val_tex_mae', 'val_ccc'], default='val_tex_mae',
                    help="model-selection metric computed on Tier A (now the validation set - see module "
                         "docstring's 2026-12-13 design change). Same semantics as cv_experiment.py's --select.")
    ap.add_argument('--patience', type=int, default=40,
                    help='early stopping patience against --select, computed on Tier A each epoch. '
                         '0 = no early stopping (train to --epochs). Default 40 matches the locked C0 recipe.')
    ap.add_argument('--repeat', type=int, default=0,
                    help='repeat index (0..9 for the 10-repeat protocol - see module docstring). Included in '
                         'the tag so repeats do not collide/skip each other, and used as --seed unless --seed '
                         'is given explicitly.')
    ap.add_argument('--seed', type=int, default=None, help='defaults to --repeat if not given')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--out', default='output/results_holdout', help='output/ is git-ignored')
    ap.add_argument('--data_root', default=None, help='override data_tier_root, e.g. data/trustworthy')
    ap.add_argument('--feature_cache_root', default=None)
    ap.add_argument('--feature_mode', choices=['legacy', 'original'], default=None)
    ap.add_argument('--pretrained_ckpt', default=None,
                    help='transformer only (§19.1, whc2027_apt_relabeling_strategy.md): backbone-only checkpoint '
                         'from test/pretrain/pretrain_dtd.py, see test/cv/cv_experiment.py for the matching flag.')
    ap.add_argument('--vlm_embeddings', default=None,
                    help='transformer only (§22/§23): path to the texture_id -> 512-dim CLIP-text-embedding '
                         'cache from src/data/build_vlm_embeddings.py - see test/cv/cv_experiment.py for the '
                         'matching flag. This is the "role 2" full-pool deployment model (§18.1), so when the '
                         'final recipe (§23.3) includes VLM conditioning, it must be passed here too, not only '
                         'in the CV confirmatory run.')
    ap.add_argument('--print_tag', action='store_true')
    ap.add_argument('--max_patches', type=int, default=None, help='smoke test only')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    if args.lds and args.group_batch:
        raise SystemExit('--lds and --group_batch are mutually exclusive (both replace the default batch sampler)')
    if (args.agg_alpha > 0 or args.var_beta > 0 or args.rank_gamma > 0) and not args.group_batch:
        raise SystemExit('--agg_alpha/--var_beta/--rank_gamma require --group_batch (see '
                         'test/cv/cv_experiment.py)')
    if args.pretrained_ckpt and args.model != 'transformer':
        raise SystemExit('--pretrained_ckpt applies to the transformer only')
    if args.vlm_embeddings and args.model != 'transformer':
        raise SystemExit('--vlm_embeddings applies to the transformer only (see test/cv/cv_experiment.py)')
    if args.seed is None:
        args.seed = args.repeat

    conf = yaml.safe_load(open('config.yaml', encoding='utf-8'))
    conf['model'] = args.model
    if args.feature_cache_root:
        conf['feature_cache_root'] = args.feature_cache_root
    if args.feature_mode:
        conf['feature_mode'] = args.feature_mode
    is_feature_model = MODEL_DATASET_TYPE.get(args.model) == 'feature'
    args.feature_mode = conf.get('feature_mode', 'original') if is_feature_model else None
    if is_feature_model:
        conf['feature_mode'] = args.feature_mode
    args.epochs = args.epochs or int(conf.get('epochs', 300))
    args.batch_size = args.batch_size or int(conf.get('batch_size', 56))
    args.lr = args.lr or float(conf.get('learning_rate', 1e-3))
    args.weight_decay = args.weight_decay if args.weight_decay is not None else float(conf.get('weight_decay', 1e-4))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # lambda_ratio is ALWAYS part of the tag, even at the 16.0 default - see the matching note in
    # test/cv/cv_experiment.py's tag() for why omitting it at the default is unsafe: the skip check right
    # below (pred.csv exists -> skip) never inspects the args that produced it, so a run from before tier
    # weighting existed could otherwise silently alias with a real lambda_ratio=16.0 run.
    tag = args.tag or (f'{args.model}_holdout_{args.loss}' + ('_lds' if args.lds else '') +
                       (f'_pk{args.group_P}x{args.group_K}' if args.group_batch else '') +
                       (f'_agg{args.agg_alpha:g}' if args.agg_alpha else '') +
                       (f'_var{args.var_beta:g}-{args.var_margin:g}' if args.var_beta else '') +
                       (f'_rank{args.rank_gamma:g}-{args.rank_margin:g}' if args.rank_gamma else '') +
                       ('_aug' if args.aug else '') +
                       ('_cos' if args.cosine else '') +
                       ('_dtdinit' if args.pretrained_ckpt else '') +  # §8's lambda-tag-collision bug: any
                       # flag that changes the actual training run must be part of the tag.
                       ('_vlm' if args.vlm_embeddings else '') +       # §23: ditto for VLM conditioning.
                       (f'_feat{args.feature_mode}' if args.feature_mode not in (None, 'legacy') else '') +
                       f'_lr{args.lambda_ratio:g}' +
                       f'_{args.select}' + (f'_pat{args.patience}' if args.patience else '_nopat') +
                       f'_rep{args.repeat:02d}')  # 2026-12-13: repeat index, see module docstring
    if args.print_tag:
        print(tag); return
    out = Path(args.out) / tag; out.mkdir(parents=True, exist_ok=True)
    if (out / 'pred.csv').exists():
        print(f'[skip] {tag} already done'); return
    json.dump(vars(args), open(out / 'args.json', 'w'), indent=1)

    set_seed(args.seed)
    random.seed(args.seed)

    dfs = build_train_pool_dataframes(conf, args.data_root)
    base, all_df, input_dim, keep = build_concat_base(conf, dfs, device, args.max_patches)
    all_df['weight'] = np.where(all_df['tier'] == "A'", args.lambda_ratio, 1.0)  # L = lambda_B*L_B + lambda_A'*L_A'
    all_df.groupby('texture').agg(gt=('roughness', 'first'), tier=('tier', 'first')).to_csv(out / 'train_labels.csv')

    df_a = build_tier_a_dataframe(conf, args.data_root)
    base_a, all_df_a, input_dim_a, keep_a = build_concat_base(conf, {'A': df_a}, device, args.max_patches)

    print(f'[data] train pool: {all_df.texture.nunique()} textures / {len(keep)} patches | '
          f'holdout (Tier A): {all_df_a.texture.nunique()} textures / {len(keep_a)} patches | '
          f'device={device} | tag={tag} | lambda_ratio={args.lambda_ratio:g}')

    y_tr = all_df.roughness.values[keep]
    w_tr = all_df.weight.values[keep]
    y_min, y_max = float(y_tr.min()), float(y_tr.max())   # normalisation from the train pool only

    ds_tr = NormalizedSubset(base, keep, y_min, y_max)
    ds_tr._y = (y_tr - y_min) / (y_max - y_min + 1e-8)
    ds_te = NormalizedSubset(base_a, keep_a, y_min, y_max)

    glcm_cols, glcm_lo, glcm_hi = None, None, None
    if args.feature_mode == 'original':                  # GLCM min-max fitted on the train pool only
        # GLCM_SLICE['original'] is a plain Python slice (e.g. slice(2891, 2955)), not an index list -
        # expand it here so glcm_cols below is JSON/deploy_meta-safe (list(map(int, slice(...))) crashes
        # with "'slice' object is not iterable"). ColumnMinMax/fancy-indexing both work the same either way.
        s = GLCM_SLICE['original']
        cols = list(range(s.start, s.stop, s.step or 1))
        F_tr = base_features(base)[keep][:, cols]
        lo, hi = F_tr.min(0), F_tr.max(0)
        ds_tr, ds_te = ColumnMinMax(ds_tr, cols, lo, hi), ColumnMinMax(ds_te, cols, lo, hi)
        ds_tr._y = (y_tr - y_min) / (y_max - y_min + 1e-8)
        glcm_cols, glcm_lo, glcm_hi = cols, lo, hi        # persisted below for deployment (role 2 checkpoint)

    vlm_cache = None
    if args.vlm_embeddings:                               # §22/§23 VLM conditioning (transformer only)
        vlm_cache = load_vlm_embedding_cache(args.vlm_embeddings)
        print(f'[VLM conditioning] loaded {len(vlm_cache)} cached texture embeddings from '
              f'{args.vlm_embeddings}', flush=True)
        ds_tr = VLMConditionWrapper(ds_tr, all_df.texture.values[keep], vlm_cache)
        ds_tr._y = (y_tr - y_min) / (y_max - y_min + 1e-8)
        ds_te = VLMConditionWrapper(ds_te, all_df_a.texture.values[keep_a], vlm_cache)

    t0 = time.time()
    model_kwargs = {'use_vlm_condition': True} if vlm_cache is not None else {}
    model = create_model(conf, input_dim=input_dim, device=device, **model_kwargs)
    if args.pretrained_ckpt:                                 # §19.1: DTD-pretrained backbone init
        load_pretrained_backbone(model, args.pretrained_ckpt, device=device)
    if is_torch_model(model):
        # 2026-12-13 design change (see module docstring): Tier A (ds_te) is now passed in as the
        # validation set for early stopping, via the same train_torch() cv_experiment.py already uses
        # for CV folds - --select/--patience apply here exactly as they do there. best_epoch is the
        # epoch whose Tier A score was best; model is loaded with that epoch's weights on return.
        model, best_epoch, hist = train_torch(
            model, ds_tr, ds_te, all_df_a.texture.values[keep_a], args, device, y_min, y_max,
            weight_tr=w_tr, train_tex=all_df.texture.values[keep])
        pd.DataFrame(hist).to_csv(out / 'train_history.csv', index=False)
        # Re-predict on Tier A with the restored best-epoch weights: this should reproduce (up to
        # eval-mode/BN-stat nondeterminism) the val_* metrics train_torch() already logged for best_epoch
        # in hist - a useful sanity check, and it's what pred.csv/meta.json's "test" block reports.
        p, g = predict(model, ds_te, device, args.batch_size, args.amp)
        ptr, gtr = predict(model, ds_tr, device, args.batch_size, args.amp)
    else:                                                  # sklearn models (lr, svr) - no validation/early
        # stopping concept (single closed-form/convex fit), so best_epoch stays -1 as before.
        best_epoch = -1
        X, yy = dataset_to_numpy(ds_tr); model.fit(X, yy, sample_weight=w_tr)
        Xt, g = dataset_to_numpy(ds_te); p = np.asarray(model.predict(Xt)).ravel()
        ptr, gtr = np.asarray(model.predict(X)).ravel(), yy
    den = lambda v: v * (y_max - y_min + 1e-8) + y_min
    p, g, ptr, gtr = den(p), den(g), den(ptr), den(gtr)

    # pred.csv/meta.json are written FIRST, before the checkpoint-save block below - that block does
    # extra format-specific work (torch.save/joblib.dump) that's more likely to break on an edge case
    # (e.g. the missing-input_dim-for-maps-models bug this line used to have), and training up to this
    # point is the expensive part (cnn_1d_simple/transformer: tens of minutes). Writing pred.csv first
    # means the (out / 'pred.csv').exists() skip check above will still work on a re-run even if the
    # checkpoint save fails for some new reason, instead of silently redoing the whole training run.
    pred_df = pd.DataFrame({'image_id': all_df_a.image_id.values[keep_a], 'texture': all_df_a.texture.values[keep_a],
                            'tier': all_df_a.tier.values[keep_a], 'gt': g, 'pred': p,
                            'repeat': args.repeat, 'model': args.model})  # repeat/model for holdout_aggregate.py
    pred_df.to_csv(out / 'pred.csv', index=False)
    lsfg = ([round(float(v), 4) for v in model.get_lsfg_weights().cpu()]
            if hasattr(model, 'get_lsfg_weights') else None)
    meta = dict(repeat=args.repeat, seed=args.seed, best_epoch=int(best_epoch),
                minutes=(time.time() - t0) / 60, lsfg_weights=lsfg,
                n_train_tex=int(all_df.texture.nunique()), n_test_tex=int(all_df_a.texture.nunique()),
                test=metrics(p, g, all_df_a.texture.values[keep_a]),
                train=metrics(ptr, gtr, all_df.texture.values[keep]))
    json.dump(meta, open(out / 'meta.json', 'w'), indent=1)
    print(f'[{tag}] test texMAE={meta["test"]["tex_mae"]:.2f} test CCC={meta["test"]["tex_ccc"]:.3f} | '
          f'train texMAE={meta["train"]["tex_mae"]:.2f} slope={meta["train"]["tex_slope"]:.2f} '
          f'({meta["minutes"]:.1f} min)', flush=True)

    # Deployment checkpoint for this "role 2" full-pool model (strategy doc §18.1 role 2 - the model
    # actually used in User Study #1-1/#2, as opposed to role 1's CV fold models which are never deployed).
    # Saved for every model (cheap), not just the transformer, so any of them can be re-used later without
    # a retrain. Carries everything src/model/export.py (or any future extractor) needs to reconstruct and
    # correctly denormalize this exact trained model: architecture name + input_dim (to rebuild via
    # create_model), the train-pool target normalization (y_min/y_max - REQUIRED to turn a raw model output
    # back into an APT-scale roughness value), and, for feature_mode='original' models, the GLCM column
    # indices + min-max fit (REQUIRED to reproduce the same input feature scaling at inference time).
    deploy_meta = dict(model=args.model,
                       # input_dim is None for "maps" models (transformer, cnn_1d_simple) - they take an
                       # image triplet, not a flat feature vector, so there is no dimensionality to record
                       # (see src/data/factory.py build_maps_base_dataset() / build_concat_base()).
                       input_dim=(int(input_dim) if input_dim is not None else None),
                       feature_mode=args.feature_mode,
                       y_min=y_min, y_max=y_max,
                       glcm_cols=(list(map(int, glcm_cols)) if glcm_cols is not None else None),
                       glcm_lo=(glcm_lo.tolist() if glcm_lo is not None else None),
                       glcm_hi=(glcm_hi.tolist() if glcm_hi is not None else None),
                       vlm_embeddings=args.vlm_embeddings)  # None, or the cache path used (§22/§23) -
                       # needed to know, at inference time, whether this checkpoint expects a vlm_embedding.
    if is_torch_model(model):
        torch.save(dict(model_state_dict=model.state_dict(), **deploy_meta), out / 'model.pt')
    else:                                                  # sklearn models (lr, svr) - no state_dict
        import joblib
        # NOTE: deploy_meta already has a 'model' key (the architecture name string, e.g. 'lr') -
        # the fitted estimator goes under 'estimator' instead to avoid a dict(model=..., **deploy_meta)
        # keyword collision (that used to raise "got multiple values for keyword argument 'model'").
        joblib.dump(dict(estimator=model, **deploy_meta), out / 'model.pkl')


if __name__ == '__main__':
    main()
