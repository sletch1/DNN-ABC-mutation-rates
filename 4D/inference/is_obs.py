"""DNN-ABC with exact importance resampling (proposal = uniform box) on the observed data sets of Study II.
Writes recovery metrics, tables/tab_main_4d.tex and figures/fig_pairs_4d.pdf.
    python inference/is_obs.py
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from sim import settings as S
from surrogate import HurdleSurrogate
import dnn_abc

N, NDRAW = 2_000_000, 20_000
TRUTH = {1: [-9, -8, 14, np.log10(0.8)], 2: [-9, np.log10(5e-8), 14, np.log10(0.8)]}
LAB = [r"$\log_{10}p_1$", r"$\log_{10}p_2$", r"$\tau$", r"$\log_{10}\delta$"]


def main():
    torch.set_num_threads(1)                      # one core, as for the timings in the paper
    sur = HurdleSurrogate(HERE.parent / "results" / "surrogate_4d.pt")
    box = np.array(S.BOX_4D); rng = np.random.default_rng(1)
    t0 = time.time()
    P = box[:, 0] + rng.random((N, 4)) * (box[:, 1] - box[:, 0])
    p0 = np.empty(N); mu = np.empty((N, 2)); sd = np.empty((N, 2))
    for i in range(0, N, 200_000):
        p0[i:i + 200_000], mu[i:i + 200_000], sd[i:i + 200_000] = sur.predict(P[i:i + 200_000])
    p0 = np.clip(p0, 1e-12, 1 - 1e-12); lsd = np.log(sd).sum(1)
    t_pred = time.time() - t0
    out = {"N": N, "predict_seconds": t_pred}; example = {}
    for case in (1, 2):
        D = np.load(HERE.parent / "data" / f"obs_4d_case{case}.npz"); truth = np.array(TRUTH[case])
        med, lo, hi, ess, sec, draws = [], [], [], [], [], []
        for k in range(len(D["obs"])):
            t0 = time.time(); x = D["obs"][k]
            f = np.array([x.mean(), x.std(ddof=1)])
            if f[0] <= 0:
                ll = np.log(p0)
            else:
                z = (np.log10(f) - mu) / sd
                ll = np.log1p(-p0) - np.log(2 * np.pi) - lsd - 0.5 * (z ** 2).sum(1)
            lp = ll - 0.5 * (((P - dnn_abc.prior_centres(float(D["mom"][k]), 4)) / 20.0) ** 2).sum(1)
            w = np.exp(lp - lp.max()); w /= w.sum()
            s = P[np.searchsorted(np.cumsum(w), (rng.random() + np.arange(NDRAW)) / NDRAW)]
            q = np.quantile(s, [0.025, 0.5, 0.975], axis=0)
            sec.append(time.time() - t0); lo.append(q[0]); med.append(q[1]); hi.append(q[2]); ess.append(1 / (w ** 2).sum())
            if k < 20:
                draws.append(s[::4].astype(np.float32))
        med, lo, hi = map(np.array, (med, lo, hi)); example[case] = draws[0]
        np.savez_compressed(HERE.parent / "results" / f"dnnis_4d_case{case}.npz", median=med, lo=lo, hi=hi,
                            ess=np.array(ess), seconds=np.array(sec), draws20=np.array(draws))
        for n, m in (("all", len(med)), ("first20", 20)):
            out[f"case{case}_{n}"] = dict(
                rmse=np.sqrt(((med[:m] - truth) ** 2).mean(0)).tolist(), length=(hi[:m] - lo[:m]).mean(0).tolist(),
                coverage=((lo[:m] <= truth) & (truth <= hi[:m])).mean(0).tolist(), seconds=float(np.mean(sec[:m])),
                ess_median=float(np.median(ess[:m])))
    json.dump(out, open(HERE.parent / "results" / "is_obs.json", "w"), indent=1); print(json.dumps(out, indent=1))

    # pairwise joint posterior densities (2D histogram with Gaussian smoothing), first data set of each case
    from scipy.ndimage import gaussian_filter
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    fig, ax = plt.subplots(4, 3, figsize=(7.5, 8.6))
    for case in (1, 2):
        s = example[case]
        for a, (i, j) in zip(ax[2 * case - 2:2 * case].ravel(), pairs):
            H, xe, ye = np.histogram2d(s[:, i], s[:, j], bins=60, range=[box[i], box[j]])
            a.imshow(gaussian_filter(H, 1.5).T, origin="lower", aspect="auto", extent=[*box[i], *box[j]], cmap="viridis")
            a.plot(TRUTH[case][i], TRUTH[case][j], "r+", ms=9, mew=1.5)
            a.set_xlabel(LAB[i], fontsize=8); a.set_ylabel(LAB[j], fontsize=8); a.tick_params(labelsize=7)
        ax[2 * case - 2, 1].set_title(f"Case {case}", fontsize=10)
    fig.tight_layout(); fig.savefig(HERE.parent / "figures" / "fig_pairs_4d.pdf")


if __name__ == "__main__":
    main()
