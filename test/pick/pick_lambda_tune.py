"""
Lambda re-tuning for the final recipe (run/run_cv.sh stage 'lambda_tune', 2026-12-16).

Unlike test/pick/pick_lambda.py (the original {8,16,27} x 2-repeat sweep, kept for reproducibility), this
implements the protocol fixed BEFORE any run (see claude/06_whc2027_paper_outline.md): every lambda in the
grid is trained with the SAME 5-fold CV x 10 repeats on the training textures only (Tier B + Tier A'; Tier A
is never loaded), and all are compared at once.

  --mode final (used by run_cv.sh): pick the lambda with the lowest mean texture MAE, EXCEPT that a smaller
               lambda whose mean lies within one standard error (SE = SD / sqrt(n_repeats)) of the best mean
               is preferred (one-standard-error rule: when the difference is within noise, take the less
               extreme weighting). -> <out>/lambda.txt + markdown table on stdout.
  --mode top   (optional, not used by run_cv.sh): list the N best lambdas -> <out>/lambda_top.txt.

    python -m test.pick.pick_lambda_tune <per_repeat.csv> --mode final --pairs 1:transformer:tag1 ... --out <dir>

<per_repeat.csv> is the file test.cv.cv_compare writes for the compared run folders (restricted to the
repeats shared by all of them).
"""
import argparse
import math
from pathlib import Path

import pandas as pd


def summarise(df, pairs):
    rows = []
    for pair in pairs:
        lam, model_key = pair.split(':', 1)
        sub = df[df.model == model_key]
        if sub.empty:
            print(f'[warn] no rows for lambda={lam} (model column {model_key!r}); skipping')
            continue
        n = len(sub)
        sd = sub.tex_MAE.std(ddof=1) if n > 1 else 0.0
        rows.append(dict(lam=float(lam), lam_str=lam, mean=sub.tex_MAE.mean(), sd=sd,
                         se=sd / math.sqrt(n) if n > 1 else 0.0, n=n,
                         slope=sub.slope.mean() if 'slope' in sub else float('nan'),
                         ccc=sub.CCC.mean() if 'CCC' in sub else float('nan')))
    if not rows:
        raise SystemExit('no lambda produced a usable tex_MAE - nothing written')
    return pd.DataFrame(rows).sort_values('mean').reset_index(drop=True)


def table(res, mark):
    md = ['| lambda | mean tex_MAE | SD | SE | slope | CCC | n repeats |', '|---|---|---|---|---|---|---|']
    for _, r in res.iterrows():
        m = mark.get(r.lam_str, '')
        md.append(f'| {r.lam_str} | {r["mean"]:.3f} | {r.sd:.3f} | {r.se:.3f} | {r.slope:.3f} | {r.ccc:.3f} | '
                  f'{int(r.n)}{m} |')
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('per_repeat_csv')
    ap.add_argument('--mode', choices=['top', 'final'], required=True)
    ap.add_argument('--pairs', nargs='+', required=True, help='lambda:model_key, e.g. 27:transformer:<tag>')
    ap.add_argument('--n_top', type=int, default=2, help='--mode top: how many lambdas go to step 2')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = summarise(pd.read_csv(a.per_repeat_csv), a.pairs)

    if a.mode == 'top':
        top = res.head(a.n_top).lam_str.tolist()
        md = ['## Lambda tuning - top candidates', '']
        md += table(res, {l: ' **<- to step 2**' for l in top})
        md += ['', f'Kept for step 2: **{" ".join(top)}** (written to {out / "lambda_top.txt"}).']
        print('\n'.join(md))
        (out / 'lambda_top.txt').write_text(' '.join(top) + '\n', encoding='utf-8')
        return

    best = res.iloc[0]
    within = res[(res['mean'] <= best['mean'] + best.se)]          # within one SE of the best mean
    chosen = within.sort_values('lam').iloc[0]                      # smallest lambda among them
    md = ['## Lambda tuning (same 5-fold CV x repeats for every lambda, training textures only)', '']
    md += table(res, {chosen.lam_str: ' **<- selected**'})
    md += ['', f'Lowest mean: lambda={best.lam_str} ({best["mean"]:.3f}, SE {best.se:.3f}). '
               f'One-SE rule -> smallest lambda with mean <= {best["mean"] + best.se:.3f}.',
           f'Selected lambda_ratio = **{chosen.lam_str}** (written to {out / "lambda.txt"}).']
    print('\n'.join(md))
    (out / 'lambda.txt').write_text(f'{chosen.lam_str}\n', encoding='utf-8')


if __name__ == '__main__':
    main()
