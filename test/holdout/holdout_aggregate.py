"""
Aggregate the 10-repeat fixed-split holdout runs produced by test/holdout/holdout_eval.py's
2026-12-13 design (see that module's docstring and claude/whc2027_vlm_conditioning_track.md): Tier A
is no longer a true held-out generalization test here - it was used directly as the validation set for
early stopping, so the numbers below describe how well each model's training loop could be driven to
fit the 8 Tier A textures, not how well it generalizes to them. This script exists to turn the 10
per-repeat pred.csv files per model into (a) a per-texture plot-ready table (mean +/- SD prediction
over repeats) and (b) a repeat-wise descriptive summary table, following the project's established
"compute per repeat, then average" convention (strategy doc §18.1/§18.3) - but WITHOUT re-running the
formal Wilcoxon/Holm-Bonferroni significance tests that test/holdout/holdout_compare.py computed for
the old true-holdout design.

**Why no formal significance testing here**: those tests assume the evaluation set is independent of
model selection. Under this design Tier A directly drove early stopping (--select/--patience computed
on Tier A every epoch), so a model's Tier A score is now a fitting result, not an independent sample -
a formal p-value computed on it would overstate certainty (the textbook problem of testing on the data
used to choose the model). What this script reports instead is purely descriptive: how big the
per-texture error is, how consistent the plot shape is across the 10 repeats (mean +/- SD), and - as a
transparent, lower-key descriptive note, not a formal test - how many of the 10 repeats had the
proposed model's texture MAE below each baseline's (a plain win count, no p-value attached).

Usage (from repository root):
    python -m test.holdout.holdout_aggregate output/results_holdout
    python -m test.holdout.holdout_aggregate output/results_holdout --runs transformer_holdout_... lr_holdout_...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DISPLAY = {'lr': 'LR', 'svr': 'SVR', 'ann': 'ANN', 'cnn_1d_wassem': 'Hassan 1D-CNN',
           'cnn_1d_scirep': 'Scirep 1D-CNN', 'cnn_1d_simple': 'Simple 1D-CNN', 'transformer': 'Transformer (ours)'}
ORDER = ['lr', 'svr', 'ann', 'cnn_1d_wassem', 'cnn_1d_scirep', 'cnn_1d_simple', 'transformer']
PRIMARY_REF = 'transformer'
PRIMARY_VS = 'cnn_1d_simple'
SECONDARY_VS = ['lr', 'svr', 'ann', 'cnn_1d_wassem', 'cnn_1d_scirep']


def tex_metrics_one_repeat(p):
    """Per-texture point estimate for one repeat's pred.csv (patches -> texture mean), then the usual
    tex_mae/slope/r/ccc set (same formulas as test/cv/cv_experiment.py's metrics(), reimplemented here
    to avoid importing the CV module's heavier dependency chain for a simple aggregation script)."""
    t = p.groupby('texture').agg(g=('gt', 'first'), pr=('pred', 'mean'))
    slope = np.polyfit(t.g, t.pr, 1)[0] if len(t) > 1 else np.nan
    r = np.corrcoef(t.g, t.pr)[0, 1] if len(t) > 2 and t.pr.std() > 1e-12 else np.nan
    ccc = 2 * np.cov(t.g, t.pr, bias=True)[0, 1] / (t.g.var(ddof=0) + t.pr.var(ddof=0) + (t.g.mean() - t.pr.mean()) ** 2)
    return dict(tex_mae=float(np.abs(t.pr - t.g).mean()), slope=float(slope), r=float(r), ccc=float(ccc)), t


def load_runs(root, dirs=None):
    """Group run folders by model. Each model should have exactly 10 repeat folders (repeat 0..9,
    distinguished by the _rep{NN} tag suffix holdout_eval.py now adds) sharing the same recipe."""
    by_model = {}
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir() or (dirs is not None and d.name not in dirs):
            continue
        pred_path, meta_path = d / 'pred.csv', d / 'meta.json'
        if not pred_path.exists():
            continue
        args = json.load(open(d / 'args.json'))
        meta = json.load(open(meta_path)) if meta_path.exists() else {}
        key = args['model']
        by_model.setdefault(key, []).append(dict(dir=d, args=args, meta=meta, P=pd.read_csv(pred_path)))
    return by_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default='output/results_holdout')
    ap.add_argument('--runs', nargs='+', default=None, help='explicit run-folder names to include')
    ap.add_argument('--expect_repeats', type=int, default=10)
    a = ap.parse_args()

    by_model = load_runs(a.root, dirs=a.runs)
    if not by_model:
        raise SystemExit(f'no holdout runs (pred.csv) found under {a.root}')

    models = [m for m in ORDER if m in by_model] + [m for m in by_model if m not in ORDER]

    per_repeat_metrics = {}   # model -> list of per-repeat metric dicts
    per_texture_pivot = {}    # model -> DataFrame indexed by texture, columns = repeat preds
    best_epochs = {}          # model -> list of best_epoch across repeats

    for m in models:
        runs = by_model[m]
        if len(runs) != a.expect_repeats:
            print(f'[warn] model={m}: found {len(runs)} repeat run(s), expected {a.expect_repeats} '
                  f'(missing repeats are just skipped, not imputed)')
        rep_metrics, tex_cols, gt_col = [], {}, None
        for run in sorted(runs, key=lambda r: r['args'].get('repeat', -1)):
            mrow, t = tex_metrics_one_repeat(run['P'])
            rep_metrics.append(mrow)
            rep_idx = run['args'].get('repeat', len(tex_cols))
            tex_cols[rep_idx] = t['pr']
            if gt_col is None:
                gt_col = t['g']
            best_epochs.setdefault(m, []).append(run['meta'].get('best_epoch'))
        per_repeat_metrics[m] = rep_metrics
        pivot = pd.DataFrame(tex_cols)
        pivot.insert(0, 'gt', gt_col)
        per_texture_pivot[m] = pivot

    # ---- repeat-wise descriptive summary table (mean +/- SD over repeats, project's §18.1 convention)
    md = ['# Holdout (Tier A, fixed split, Tier A used as validation for model selection)', '',
          '**Tier A was used directly for early stopping (--select/--patience) under this design — these '
          'numbers describe in-sample fit quality, not held-out generalization. See '
          'test/holdout/holdout_eval.py\'s module docstring for why.**', '',
          f'## Repeat-wise metrics (mean ± SD over {a.expect_repeats} repeats, each repeat = one fixed-split '
          'training run with a different seed)', '',
          '| Model | Texture MAE | slope | r | CCC | best_epoch (median, range) |', '|---' * 5 + '|']
    for m in models:
        rows = per_repeat_metrics[m]
        mae = np.array([r['tex_mae'] for r in rows])
        slope = np.array([r['slope'] for r in rows])
        rr = np.array([r['r'] for r in rows])
        ccc = np.array([r['ccc'] for r in rows])
        be = [b for b in best_epochs[m] if b is not None and b >= 0]
        be_txt = f'{int(np.median(be))} ({min(be)}-{max(be)})' if be else '–'
        md.append(f'| {DISPLAY.get(m, m)} | {mae.mean():.2f} ± {mae.std():.2f} | '
                  f'{np.nanmean(slope):.3f} ± {np.nanstd(slope):.3f} | '
                  f'{np.nanmean(rr):.3f} ± {np.nanstd(rr):.3f} | '
                  f'{np.nanmean(ccc):.3f} ± {np.nanstd(ccc):.3f} | {be_txt} |')

    # ---- per-texture plot-ready table (mean +/- SD prediction over repeats) - the actual "plausible
    # plot" deliverable: one row per (model, texture) with gt, pred_mean, pred_sd.
    plot_rows = []
    for m in models:
        piv = per_texture_pivot[m]
        rep_cols = [c for c in piv.columns if c != 'gt']
        for tex, row in piv.iterrows():
            vals = row[rep_cols].values.astype(float)
            plot_rows.append(dict(model=m, texture=tex, gt=float(row['gt']),
                                  pred_mean=float(np.nanmean(vals)), pred_sd=float(np.nanstd(vals)),
                                  n_repeats=int(np.sum(~np.isnan(vals)))))
    plot_df = pd.DataFrame(plot_rows).sort_values(['model', 'gt'])
    plot_df.to_csv(Path(a.root) / 'HOLDOUT_TIER_A_PLOT_DATA.csv', index=False)

    md += ['', '## Per-texture prediction (mean ± SD over repeats) — see HOLDOUT_TIER_A_PLOT_DATA.csv '
           'for the full table used to draw the plot', '']
    if PRIMARY_REF in per_texture_pivot:
        sub = plot_df[plot_df.model == PRIMARY_REF].sort_values('gt')
        md += ['| Texture | gt | pred (mean ± SD) |', '|---' * 3 + '|']
        for _, row in sub.iterrows():
            # NOTE: row.gt would call the pandas Series.gt (greater-than) method, not the 'gt' column -
            # must use bracket indexing here.
            md.append(f"| {row['texture']} | {row['gt']:.1f} | {row['pred_mean']:.1f} ± {row['pred_sd']:.1f} |")

    # ---- descriptive win-count (NOT a significance test - see module docstring): how many of the 10
    # repeats had Ours' texture MAE below each baseline's, repeat-for-repeat (same seed index).
    if PRIMARY_REF in per_repeat_metrics:
        ref_mae = np.array([r['tex_mae'] for r in per_repeat_metrics[PRIMARY_REF]])
        md += ['', '## Descriptive repeat-wise win count (NOT a significance test — Tier A drove model '
               'selection here, so a formal p-value would overstate certainty; see module docstring)', '',
               '| Comparison | Ours better (out of N repeats) | mean ΔtexMAE (baseline − ours) |', '|---' * 3 + '|']
        for key in [PRIMARY_VS] + SECONDARY_VS:
            if key not in per_repeat_metrics:
                continue
            o_mae = np.array([r['tex_mae'] for r in per_repeat_metrics[key]])
            n = min(len(ref_mae), len(o_mae))
            wins = int(np.sum(ref_mae[:n] < o_mae[:n]))
            md.append(f'| vs {DISPLAY.get(key, key)} | {wins}/{n} | {(o_mae[:n] - ref_mae[:n]).mean():+.3f} |')

    text = '\n'.join(md)
    (Path(a.root) / 'HOLDOUT_SUMMARY.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
