"""Final test on beaches the model has never seen and that were not used to make any design choices.

Trains each model once on every spot in data/ (the ten development spots), then
scores it on every spot in data_test/ (held-out beaches listed in test_spots.json).

Also tests per-beach calibration: label K days at the new beach, fit a linear
correction (true Hs ~ a * predicted Hs + b) on those, and score the remaining
days. Repeated with different random K-day samples and averaged.

Usage:
    ~/.venvs/gee/bin/python test_unseen.py
    ~/.venvs/gee/bin/python test_unseen.py --calib-days 5
Outputs go to results_test/.
"""

import argparse
import csv
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import train as T

warnings.filterwarnings("ignore", message=".*y_pred contains classes not in y_true.*")
M_TO_FT = 3.28084
IDX = {c: i for i, c in enumerate(T.CLASSES)}


def hs_to_class(hs):
    ft = hs * M_TO_FT
    return np.array([T.CLASSES[min(np.searchsorted([2, 4, 6, 8], f, side="right"), 4)] for f in ft])


def scores(y_cls, pred_cls, y_hs, pred_hs):
    return {
        "n": int(len(y_cls)),
        "accuracy": round(accuracy_score(y_cls, pred_cls), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_cls, pred_cls), 3),
        "within_one_class": round(float(np.mean([abs(IDX[a] - IDX[b]) <= 1
                                                 for a, b in zip(y_cls, pred_cls)])), 3),
        "hs_mae_m": round(mean_absolute_error(y_hs, pred_hs), 3),
        "hs_corr": round(float(np.corrcoef(y_hs, pred_hs)[0, 1]), 3),
    }


def load(data_dir, device):
    spots = sorted(d for d in os.listdir(data_dir)
                   if os.path.exists(os.path.join(data_dir, d, "index.csv")))
    rows, white, swell, swell_nir, cnn = [], [], [], [], []
    for s in spots:
        r, imgs = T.load_spot(data_dir, s)
        mask = T.sea_mask(imgs)
        size, tiles = T.swell_tiles(mask)
        print(f"  {s}: {len(r)} images, sea mask {mask.mean():.0%}, "
              f"{len(tiles)} swell tiles of {size}px", flush=True)
        rows += [dict(x, spot=s) for x in r]
        white.append(T.whitewater_features(imgs, mask))
        swell.append(T.swell_features(imgs, mask))
        nir = T.load_nir(data_dir, s, r)
        if nir is None:
            print(f"    no NIR files for {s}; NIR features set to 0")
            swell_nir.append(np.zeros((len(r), 4 + len(T.NIR_BANDS))))
        else:
            fn, n_t, t_size = T.nir_swell_features(nir)
            print(f"    NIR {nir.shape[1]}x{nir.shape[2]}px, {n_t} swell tiles of {t_size}px", flush=True)
            swell_nir.append(fn)
            del nir
        cnn.append(T.cnn_features(imgs, device))
    return (spots, rows, np.concatenate(white), np.concatenate(swell),
            np.concatenate(swell_nir), np.concatenate(cnn))


def periods(rows):
    """Modelled swell period per image; the odd missing value gets its spot's median."""
    per = np.array([float(r["period_s"]) if r.get("period_s") else np.nan for r in rows])
    spot = np.array([r["spot"] for r in rows])
    for s in set(spot):
        m = (spot == s) & np.isnan(per)
        per[m] = np.nanmedian(per[spot == s])
    return per


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-data", default=os.path.join(here, "data"))
    ap.add_argument("--test-data", default=os.path.join(here, "data_test"))
    ap.add_argument("--out", default=os.path.join(here, "results_test"))
    ap.add_argument("--calib-days", type=int, default=10)
    ap.add_argument("--calib-repeats", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    print("training spots:")
    tr_spots, tr_rows, tr_white, tr_swell, tr_nir, tr_cnn = load(args.train_data, device)
    print("test spots (never seen):")
    te_spots, te_rows, te_white, te_swell, te_nir, te_cnn = load(args.test_data, device)

    y_tr = np.array([r["size_class"] for r in tr_rows])
    hs_tr = np.array([float(r["hs_m"]) for r in tr_rows])
    y_te = np.array([r["size_class"] for r in te_rows])
    hs_te = np.array([float(r["hs_m"]) for r in te_rows])
    spot_te = np.array([r["spot"] for r in te_rows])
    per_tr, per_te = periods(tr_rows), periods(te_rows)

    feats = {
        "whitewater": (tr_white, te_white),
        "swell": (tr_swell, te_swell),
        "white+swell": (np.hstack([tr_white, tr_swell]), np.hstack([te_white, te_swell])),
        "swell_nir": (tr_nir, te_nir),
        "white+swell_nir": (np.hstack([tr_white, tr_nir]), np.hstack([te_white, te_nir])),
        "cnn": (tr_cnn, te_cnn),
        "cnn+white": (np.hstack([tr_cnn, tr_white]), np.hstack([te_cnn, te_white])),
    }
    majority = max(set(y_tr), key=list(y_tr).count)
    period_preds = {"majority_class": np.full(len(y_te), np.median(per_tr))}
    preds = {"majority_class": (np.full(len(y_te), majority), np.full(len(y_te), np.median(hs_tr)))}
    for name, (Xtr, Xte) in feats.items():
        big = Xtr.shape[1] > 100
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=0.1 if big else 1.0, class_weight="balanced", max_iter=5000)).fit(Xtr, y_tr)
        reg = make_pipeline(StandardScaler(), Ridge(alpha=100.0 if big else 1.0)).fit(Xtr, hs_tr)
        preds[name] = (clf.predict(Xte), reg.predict(Xte))
        reg_t = make_pipeline(StandardScaler(), Ridge(alpha=100.0 if big else 1.0)).fit(Xtr, per_tr)
        period_preds[name] = reg_t.predict(Xte)

    # Overall and per-beach scores, no calibration
    results = {"overall": {}, "per_spot": {s: {} for s in te_spots}}
    def period_scores(t, p):
        return {"period_mae_s": round(float(np.abs(t - p).mean()), 3),
                "period_corr": round(float(np.corrcoef(t, p)[0, 1]), 3) if p.std() > 0 else 0.0}

    for name, (pc, ph) in preds.items():
        pp = period_preds[name]
        results["overall"][name] = {**scores(y_te, pc, hs_te, ph), **period_scores(per_te, pp)}
        for s in te_spots:
            m = spot_te == s
            results["per_spot"][s][name] = {**scores(y_te[m], pc[m], hs_te[m], ph[m]),
                                            **period_scores(per_te[m], pp[m])}

    # Per-beach calibration with K labelled days (classes come from the calibrated Hs)
    rng = np.random.default_rng(0)
    K = args.calib_days
    calib = {}
    for name in feats:
        ph = preds[name][1]
        calib[name] = {}
        all_true_c, all_pred_c, all_true_h, all_pred_h = [], [], [], []
        for s in te_spots:
            idx = np.where(spot_te == s)[0]
            reps = []
            for _ in range(args.calib_repeats):
                cal = rng.choice(idx, K, replace=False)
                rest = np.setdiff1d(idx, cal)
                a, b = np.polyfit(ph[cal], hs_te[cal], 1)
                ph_rest = np.clip(a * ph[rest] + b, 0.05, None)
                reps.append(scores(y_te[rest], hs_to_class(ph_rest), hs_te[rest], ph_rest))
                if _ == 0:
                    all_true_c += list(y_te[rest]); all_pred_c += list(hs_to_class(ph_rest))
                    all_true_h += list(hs_te[rest]); all_pred_h += list(ph_rest)
            calib[name][s] = {k: round(float(np.mean([r[k] for r in reps])), 3) for k in reps[0]}
        calib[name]["overall_first_repeat"] = scores(np.array(all_true_c), np.array(all_pred_c),
                                                     np.array(all_true_h), np.array(all_pred_h))
    results[f"calibrated_{K}_days"] = calib

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"train_spots": tr_spots, "test_spots": te_spots,
                   "n_train": len(tr_rows), "n_test": len(te_rows),
                   "test_class_counts": {c: int((y_te == c).sum()) for c in T.CLASSES},
                   "results": results}, f, indent=2)
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["spot", "date", "file", "hs_m", "true_class"]
                   + [f"pred_{n}" for n in feats] + [f"pred_hs_{n}" for n in feats])
        for i, r in enumerate(te_rows):
            w.writerow([r["spot"], r["date"], r["file"], r["hs_m"], y_te[i]]
                       + [preds[n][0][i] for n in feats] + [round(float(preds[n][1][i]), 2) for n in feats])

    fig, axes = plt.subplots(1, len(te_spots), figsize=(4 * len(te_spots), 4.2), squeeze=False)
    for ax, s in zip(axes[0], te_spots):
        m = spot_te == s
        for name, c in (("whitewater", "C0"), ("white+swell_nir", "C3")):
            ax.scatter(hs_te[m], preds[name][1][m], s=8, alpha=0.5, c=c,
                       label=f"{name} r={results['per_spot'][s][name]['hs_corr']}")
        lim = [0, max(hs_te[m].max(), 4) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, title=s, xlabel="wave model Hs (m)")
        ax.legend(fontsize=7)
    axes[0][0].set_ylabel("predicted from image (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "hs_scatter_unseen.png"), dpi=110)
    plt.close(fig)

    def table(title, res):
        print(f"\n{title}")
        print(f"{'model':<15}{'n':>6}{'acc':>7}{'bal_acc':>9}{'±1 cls':>8}{'Hs MAE':>8}{'Hs r':>7}{'T MAE':>7}{'T r':>7}")
        for name, m in res.items():
            print(f"{name:<15}{m['n']:>6}{m['accuracy']:>7}{m['balanced_accuracy']:>9}"
                  f"{m['within_one_class']:>8}{m['hs_mae_m']:>8}{m['hs_corr']:>7}"
                  f"{m['period_mae_s']:>7}{m['period_corr']:>7}")

    print(f"\nTrained on {len(tr_rows)} images from {len(tr_spots)} spots; "
          f"testing on {len(te_rows)} images from {len(te_spots)} unseen spots")
    print("test classes: " + ", ".join(f"{c}={int((y_te == c).sum())}" for c in T.CLASSES))
    table("ALL TEST BEACHES, no calibration", results["overall"])
    for s in te_spots:
        table(f"{s}, no calibration", results["per_spot"][s])
    print(f"\nWITH {K}-DAY CALIBRATION per beach (mean of {args.calib_repeats} random draws, scored on the other days)")
    print(f"{'model':<15}{'spot':<14}{'acc':>7}{'bal_acc':>9}{'±1 cls':>8}{'Hs MAE':>8}{'Hs r':>7}")
    for name in feats:
        for s in te_spots:
            m = calib[name][s]
            print(f"{name:<15}{s:<14}{m['accuracy']:>7}{m['balanced_accuracy']:>9}"
                  f"{m['within_one_class']:>8}{m['hs_mae_m']:>8}{m['hs_corr']:>7}")


if __name__ == "__main__":
    main()
