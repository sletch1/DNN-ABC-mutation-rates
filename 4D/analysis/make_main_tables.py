"""Main-text tables tab_main_1d.tex and tab_main_4d.tex (run after inference/is_obs.py)."""
import json, re
from pathlib import Path
R = Path(__file__).resolve().parents[2]
# ---------- tables generated for the main text ----------
rows = lambda f: [r for r in (R/'tables'/f).read_text().split('\n') if '&' in r]
mse, cov = rows('tab1d_mse.tex'), rows('tab1d_cov.tex')
t1 = []
for m, c in zip(mse, cov):
    m = [x.strip() for x in m.replace('\\\\', '').split('&')]; c = [x.strip() for x in c.replace('\\\\', '').split('&')]
    strip = lambda x: re.sub(r'\\textbf\{([^ ]+) \(.*', r'\1', x).split(' (')[0]
    t1.append(' & '.join([m[0], m[1]] + [strip(x) for x in m[4:7]] + [x.split(' (')[0] for x in c[2:5]]) + r' \\')
(R/'tables/tab_main_1d.tex').write_text('\n'.join([r'\begin{tabular}{rrcccccc}', r'\toprule',
    r' & & \multicolumn{3}{c}{MSE of $\hat p$} & \multicolumn{3}{c}{Coverage of the $95\%$ interval}\\',
    r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
    r'$p$ & $J$ & Exact & GPS-ABC & DNN-ABC & Exact & GPS-ABC & DNN-ABC \\', r'\midrule', *t1, r'\bottomrule', r'\end{tabular}']) + '\n')
J = json.load(open(R/'4D/results/is_obs.json'))
gps = {1: ([0.321,0.078,3.567,0.033],[3.707,1.596,17.879,0.500],[1,1,1,1]), 2: ([0.292,0.085,4.551,0.036],[3.625,1.015,17.236,0.423],[1,1,1,1])}
names = [r'$\log_{10}p_1$', r'$\log_{10}p_2$', r'$\tau$', r'$\log_{10}\delta$']
t2 = []
for c in (1, 2):
    d = J[f'case{c}_first20']
    for i, n in enumerate(names):
        t2.append(f"{c if i == 0 else ''} & {n} & {gps[c][0][i]:.3f} & {d['rmse'][i]:.3f} & {gps[c][1][i]:.2f} & {d['length'][i]:.2f} & {gps[c][2][i]:.2f} & {d['coverage'][i]:.2f} \\\\")
    if c == 1: t2.append(r'\midrule')
(R/'tables/tab_main_4d.tex').write_text('\n'.join([r'\begin{tabular}{llcccccc}', r'\toprule',
    r' & & \multicolumn{2}{c}{RMSE} & \multicolumn{2}{c}{$95\%$ interval length} & \multicolumn{2}{c}{Coverage}\\',
    r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
    r'Case & Parameter & GPS-ABC & DNN-ABC & GPS-ABC & DNN-ABC & GPS-ABC & DNN-ABC \\', r'\midrule', *t2, r'\bottomrule', r'\end{tabular}']) + '\n')
