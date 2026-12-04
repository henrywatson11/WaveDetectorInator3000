"""Train and evaluate wave-size classifiers on the downloaded, auto-labelled images.

Fixes the problems in WaveDetetorModelMK2.ipynb:
  * labels come from index.csv row-by-row with each image, so they can't drift
    out of order (the notebook paired a shuffled generator with a sorted list)
  * the pretrained CNN is actually used for features (the notebook replaced
    InceptionV3 with its small CNN's 4-value softmax)
  * evaluation is cross-validation instead of one tiny split: leave-one-year-out
    (new days at known beaches) and, with 2+ spots, leave-one-beach-out (a
    beach the model has never seen), so every image is tested by a model that
    never saw that year / that beach

Compares feature sets with the same logistic regression (size class) and
ridge regression (wave height, and swell period as a check):
  season      - day-of-year only. If this does as well as the image models, they
                are just learning "winter = big waves", not seeing waves.
  whitewater  - fraction of bright (breaking-wave) pixels over the sea.
  swell       - swell-line spacing from the power spectrum of offshore sea tiles.
  white+swell - both hand-made sets.
  swell_nir   - swell-line spacing and surface texture from raw near-infrared
                over a 6 km box (gee_download.py --nir); usually cleaner than RGB.
  white+swell_nir - whitewater + NIR swell.
  cnn         - frozen ImageNet ResNet-50 features (like the original idea).
  cnn+white   - ResNet-50 + whitewater.

Usage:
    ~/.venvs/gee/bin/python train.py                 # all spots with an index.csv
    ~/.venvs/gee/bin/python train.py --spot biarritz
Outputs go to results/.
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from scipy import ndimage
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             ConfusionMatrixDisplay, confusion_matrix,
                             mean_absolute_error)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["0-2", "2-4", "4-6", "6-8", "8+"]
BRIGHT_LEVELS = [110, 140, 170, 200, 230]


def load_spot(data_dir, spot):
    with open(os.path.join(data_dir, spot, "index.csv")) as f:
        rows = [r for r in csv.DictReader(f) if r.get("size_class")]
    imgs = np.stack([
        np.asarray(Image.open(os.path.join(data_dir, spot, r["file"])).convert("RGB"))
        for r in rows
    ])
    return rows, imgs


def sea_mask(imgs):
    """Pixels that are water on a typical day: dark and bluish in the per-pixel median.

    The median over all dates removes transient whitewater, so the surf zone is
    included as sea. Computed per spot from its own images, so no labels are used.
    """
    med = np.median(imgs.astype(np.float32), axis=0)
    r, g, b = med[..., 0], med[..., 1], med[..., 2]
    brightness = med.mean(axis=2)
    # sea is blue~green >> red; dark forest is also low-red but has blue ~half of green
    water = (brightness < 90) & (b + g > 1.6 * r) & (b > 0.85 * g)
    # Dark roofs and trees also pass the colour test; keep only the largest
    # connected region (the open sea), then fill small holes like rocks/foam.
    labels, n = ndimage.label(ndimage.binary_opening(water, iterations=2))
    if n == 0:
        return water
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
    sea = labels == (np.argmax(sizes) + 1)
    # The surf zone itself is often turbid or foamy in the median, so it fails
    # the strict water test. Grow the sea up to ~250 m toward shore through
    # anything that isn't clearly land: sand and roofs are red > blue,
    # vegetation is green >> blue; foam and turbid water are neither.
    not_land = (b >= 0.95 * r) & (b > 0.75 * g)
    for _ in range(25):
        sea = sea | (ndimage.binary_dilation(sea) & not_land)
    return ndimage.binary_fill_holes(ndimage.binary_closing(sea, iterations=3))


def whitewater_features(imgs, mask):
    sea = imgs[:, mask].astype(np.float32)          # (n, pixels, 3)
    bright = sea.min(axis=2)                       # white = all channels high
    feats = [(bright > t).mean(axis=1) for t in BRIGHT_LEVELS]
    feats += [sea.mean(axis=(1, 2)), sea.std(axis=(1, 2))]
    return np.stack(feats, axis=1)


PIX_M = 10.0                                       # Sentinel-2 RGB pixel size
SWELL_BANDS = [(50, 100), (100, 160), (160, 250), (250, 500)]   # wavelength bands, metres


def swell_tiles(mask):
    """Square tiles fully inside the offshore sea, away from the surf zone and coast.

    The mask is shrunk by ~250 m so breaking-wave foam and the shoreline (which
    would dominate the spectrum) are excluded. Uses the biggest tile size that
    gives at least a few tiles: longer tiles resolve longer swell wavelengths.
    """
    core = ndimage.binary_erosion(mask, iterations=25)
    H, W = core.shape
    for size, min_tiles in ((96, 3), (64, 2), (48, 1)):
        tiles = [(y, x) for y in range(0, H - size + 1, 16) for x in range(0, W - size + 1, 16)
                 if core[y:y + size, x:x + size].all()]
        if len(tiles) >= min_tiles:
            return size, tiles
    return None, []


def swell_features(imgs, mask, pad=256):
    """Swell-line spacing from the 2D power spectrum of offshore sea tiles.

    Swell lines show as faint regular stripes; their spacing is the wavelength,
    which grows with swell period (deep water: wavelength = 1.56 * period^2 m,
    shorter in shallow water). Returns per image:
      log mean wavelength (power-weighted, 50-500 m),
      implied deep-water period sqrt(mean wavelength / 1.56),
      peak contrast (spectral peak / median power, i.e. how clear the lines are),
      share of power in each SWELL_BANDS wavelength band.
    """
    size, tiles = swell_tiles(mask)
    n_feats = 3 + len(SWELL_BANDS)
    if not tiles:
        return np.zeros((len(imgs), n_feats))
    win = np.outer(np.hanning(size), np.hanning(size))
    f = np.fft.fftfreq(pad, d=PIX_M)
    k = np.hypot(*np.meshgrid(f, f))                # cycles per metre
    with np.errstate(divide="ignore"):
        L = np.where(k > 0, 1 / k, np.inf)
    band = (L >= 50) & (L <= 500)
    Lb = L[band]
    out = np.zeros((len(imgs), n_feats))
    for i, im in enumerate(imgs):
        g = im.astype(np.float32).mean(axis=2)
        P = np.zeros((pad, pad))
        for y, x in tiles:
            t = g[y:y + size, x:x + size]
            P += np.abs(np.fft.fft2((t - t.mean()) * win, s=(pad, pad))) ** 2
        pb = P[band]
        total = pb.sum()
        if total <= 0:                              # perfectly flat tiles (e.g. saturated)
            continue
        w = pb / total
        mean_L = float(np.exp((w * np.log(Lb)).sum()))
        out[i, 0] = np.log(mean_L)
        out[i, 1] = np.sqrt(mean_L / 1.56)
        out[i, 2] = np.log(pb.max() / np.median(pb))
        out[i, 3:] = [w[(Lb >= lo) & (Lb < hi)].sum() for lo, hi in SWELL_BANDS]
    return out


NIR_BANDS = [(50, 100), (100, 160), (160, 250), (250, 400), (400, 640)]   # metres


def load_nir(data_dir, spot, rows):
    """Raw near-infrared arrays (6 km box) for these rows, or None if any are missing.

    Downloaded with `gee_download.py --nir`. All dates share one grid; crop to the
    smallest shape in case Earth Engine returns an extra row or column.
    """
    paths = [os.path.join(data_dir, spot, r["file"].replace(".png", "_nir.npz")) for r in rows]
    if not all(os.path.exists(p) for p in paths):
        return None
    arrs = [np.load(p)["nir"] for p in paths]
    h, w = min(a.shape[0] for a in arrs), min(a.shape[1] for a in arrs)
    return np.stack([a[:h, :w] for a in arrs])


def nir_sea_mask(nir):
    """Open sea in the NIR box: water is near-black in NIR (median reflectance < 0.06)."""
    water = np.median(nir, axis=0) < 600
    labels, n = ndimage.label(ndimage.binary_opening(water, iterations=2))
    if n == 0:
        return water
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
    return ndimage.binary_fill_holes(labels == (np.argmax(sizes) + 1))


def nir_tiles(sea):
    """Offshore tiles at least ~250 m from shore (keeps surf-zone foam out)."""
    core = ndimage.binary_erosion(sea, iterations=25)
    H, W = core.shape
    for size, stride, need in ((128, 32, 3), (96, 24, 3), (64, 16, 2)):
        tiles = [(y, x) for y in range(0, H - size + 1, stride) for x in range(0, W - size + 1, stride)
                 if core[y:y + size, x:x + size].all()]
        if len(tiles) >= need:
            return size, tiles
    return None, []


def nir_swell_features(nir, pad=256):
    """Swell-line spacing from NIR, like swell_features but on raw 16-bit infrared.

    Per image: log mean wavelength, implied deep-water period, peak contrast,
    surface texture (tile std / mean, i.e. roughness and glint), and the share of
    power in each NIR_BANDS wavelength band. Each tile is clipped to its 1st-99th
    percentile so boats and stray foam don't dominate the spectrum.
    """
    n_feats = 4 + len(NIR_BANDS)
    sea = nir_sea_mask(nir)
    size, tiles = nir_tiles(sea)
    if not tiles:
        return np.zeros((len(nir), n_feats)), 0, None
    win = np.outer(np.hanning(size), np.hanning(size))
    f = np.fft.fftfreq(pad, d=PIX_M)
    k = np.hypot(*np.meshgrid(f, f))
    with np.errstate(divide="ignore"):
        L = np.where(k > 0, 1 / k, np.inf)
    band = (L >= 50) & (L <= 640)
    Lb = L[band]
    out = np.zeros((len(nir), n_feats))
    for i, im in enumerate(nir):
        P = np.zeros((pad, pad))
        texture = []
        for y, x in tiles:
            t = im[y:y + size, x:x + size].astype(np.float32)
            lo, hi = np.percentile(t, [1, 99])
            t = np.clip(t, lo, hi)
            m = t.mean()
            texture.append(t.std() / (m + 1))
            P += np.abs(np.fft.fft2((t - m) * win, s=(pad, pad))) ** 2
        pb = P[band]
        total = pb.sum()
        if total <= 0:
            continue
        w = pb / total
        mean_L = float(np.exp((w * np.log(Lb)).sum()))
        out[i, :4] = [np.log(mean_L), np.sqrt(mean_L / 1.56),
                      np.log(pb.max() / np.median(pb)), np.log(np.mean(texture) + 1e-6)]
        out[i, 4:] = [w[(Lb >= lo) & (Lb < hi)].sum() for lo, hi in NIR_BANDS]
    return out, len(tiles), size


def cnn_features(imgs, device):
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    prep = weights.transforms()                    # resize 232 -> crop 224, ImageNet normalize
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            batch = torch.stack([prep(Image.fromarray(im)) for im in imgs[i:i + 32]]).to(device)
            # average with the horizontally flipped view for slightly steadier features
            f = (model(batch) + model(torch.flip(batch, dims=[3]))) / 2
            out.append(f.cpu().numpy())
    return np.concatenate(out)


def season_features(rows):
    doy = np.array([int(np.datetime64(r["date"]).astype("datetime64[D]").astype(int)) % 365.25 for r in rows])
    ang = 2 * np.pi * doy / 365.25
    return np.stack([np.sin(ang), np.cos(ang)], axis=1)


def evaluate(name, X, y_cls, y_hs, groups, out_dir, cv_name, y_per=None):
    cv = LeaveOneGroupOut()
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=0.1 if X.shape[1] > 100 else 1.0,
                                           class_weight="balanced", max_iter=5000))
    pred = cross_val_predict(clf, X, y_cls, cv=cv, groups=groups)
    reg = make_pipeline(StandardScaler(), Ridge(alpha=100.0 if X.shape[1] > 100 else 1.0))
    hs_pred = cross_val_predict(reg, X, y_hs, cv=cv, groups=groups)
    per_scores = {}
    if y_per is not None:
        per_pred = cross_val_predict(reg, X, y_per, cv=cv, groups=groups)
        per_scores = {
            "period_mae_s": round(mean_absolute_error(y_per, per_pred), 3),
            "period_corr": round(float(np.corrcoef(y_per, per_pred)[0, 1]), 3),
        }

    labels = [c for c in CLASSES if c in set(y_cls)]
    cm = confusion_matrix(y_cls, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(cm, display_labels=[f"{c} ft" for c in labels]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{name}: leave-one-{cv_name}-out")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"confusion_{cv_name}_{name}.png"), dpi=120)
    plt.close(fig)

    # "within one class": predicted bin is the true bin or a neighbour
    idx = {c: i for i, c in enumerate(CLASSES)}
    within1 = np.mean([abs(idx[a] - idx[b]) <= 1 for a, b in zip(y_cls, pred)])
    return {
        "accuracy": round(accuracy_score(y_cls, pred), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_cls, pred), 3),
        "within_one_class": round(float(within1), 3),
        "hs_mae_m": round(mean_absolute_error(y_hs, hs_pred), 3),
        "hs_corr": round(float(np.corrcoef(y_hs, hs_pred)[0, 1]), 3),
        **per_scores,
    }, pred, hs_pred


def print_table(title, results):
    print(f"\n{title}")
    print(f"{'model':<15}{'acc':>7}{'bal_acc':>9}{'±1 cls':>8}{'Hs MAE':>8}{'Hs r':>7}{'T MAE':>7}{'T r':>7}")
    for name, m in results.items():
        print(f"{name:<15}{m['accuracy']:>7}{m['balanced_accuracy']:>9}"
              f"{m.get('within_one_class', ''):>8}{m['hs_mae_m']:>8}{m.get('hs_corr', ''):>7}"
              f"{m.get('period_mae_s', ''):>7}{m.get('period_corr', ''):>7}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(here, "data"))
    ap.add_argument("--spot", action="append", help="spot(s) to use; default all")
    ap.add_argument("--out", default=os.path.join(here, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    spots = args.spot or sorted(d for d in os.listdir(args.data)
                                if os.path.exists(os.path.join(args.data, d, "index.csv")))
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    rows, white, cnn, swell, swell_nir = [], [], [], [], []
    for spot in spots:
        r, imgs = load_spot(args.data, spot)
        mask = sea_mask(imgs)
        plt.imsave(os.path.join(args.out, f"sea_mask_{spot}.png"), mask, cmap="gray")
        size, tiles = swell_tiles(mask)
        print(f"{spot}: {len(r)} images, sea mask {mask.mean():.0%} of frame, "
              f"{len(tiles)} swell tiles of {size}px", flush=True)
        rows += [dict(x, spot=spot) for x in r]
        white.append(whitewater_features(imgs, mask))
        swell.append(swell_features(imgs, mask))
        nir = load_nir(args.data, spot, r)
        if nir is None:
            print(f"  {spot}: no NIR files (run gee_download.py --nir); NIR features set to 0")
            swell_nir.append(np.zeros((len(r), 4 + len(NIR_BANDS))))
        else:
            fn, n_t, t_size = nir_swell_features(nir)
            print(f"  {spot}: NIR {nir.shape[1]}x{nir.shape[2]}px, {n_t} swell tiles of {t_size}px", flush=True)
            swell_nir.append(fn)
            del nir
        cnn.append(cnn_features(imgs, device))
    white, cnn, swell = np.concatenate(white), np.concatenate(cnn), np.concatenate(swell)
    swell_nir = np.concatenate(swell_nir)

    y_cls = np.array([r["size_class"] for r in rows])
    y_hs = np.array([float(r["hs_m"]) for r in rows])
    spot_of = np.array([r["spot"] for r in rows])
    # a handful of images have no modelled period: use that spot's median
    y_per = np.array([float(r["period_s"]) if r.get("period_s") else np.nan for r in rows])
    for s in spots:
        m = (spot_of == s) & np.isnan(y_per)
        y_per[m] = np.nanmedian(y_per[spot_of == s])
    season = season_features(rows)

    feature_sets = {
        "season": season,
        "whitewater": white,
        "swell": swell,
        "white+swell": np.hstack([white, swell]),
        "swell_nir": swell_nir,
        "white+swell_nir": np.hstack([white, swell_nir]),
        "cnn": cnn,
        "cnn+white": np.hstack([cnn, white]),
    }

    # Two tests:
    #   year - hold out one calendar year at a time (all spots); "can it read
    #          new days at beaches it knows?"
    #   spot - hold out one beach at a time; "can it read a beach it has never
    #          seen?" This is the one that matters for finding new surf spots.
    cvs = {"year": np.array([r["date"][:4] for r in rows])}
    if len(spots) > 1:
        cvs["spot"] = spot_of

    majority = DummyClassifier(strategy="most_frequent").fit(y_cls, y_cls).predict(y_cls)
    baseline = {
        "accuracy": round(accuracy_score(y_cls, majority), 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_cls, majority), 3),
        "hs_mae_m": round(mean_absolute_error(y_hs, np.full_like(y_hs, np.median(y_hs))), 3),
    }
    all_results, preds, per_spot = {}, {}, {}
    for cv_name, groups in cvs.items():
        results = {"majority_class": baseline}
        for name, X in feature_sets.items():
            results[name], preds[(cv_name, name)], preds[(cv_name, name + "_hs")] = evaluate(
                name, X, y_cls, y_hs, groups, args.out, cv_name, y_per=y_per)
        all_results[cv_name] = results

    # per-beach scores for the beach-held-out test (each beach scored by a
    # model that never saw it)
    if "spot" in cvs:
        for name in ("whitewater", "white+swell", "white+swell_nir", "cnn+white"):
            p, ph = preds[("spot", name)], preds[("spot", name + "_hs")]
            per_spot[name] = {}
            for s in spots:
                m = spot_of == s
                per_spot[name][s] = {
                    "n": int(m.sum()),
                    "balanced_accuracy": round(balanced_accuracy_score(y_cls[m], p[m]), 3),
                    "hs_mae_m": round(mean_absolute_error(y_hs[m], ph[m]), 3),
                    "hs_corr": round(float(np.corrcoef(y_hs[m], ph[m])[0, 1]), 3),
                }

    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"spots": spots, "n_images": len(rows),
                   "class_counts": {c: int((y_cls == c).sum()) for c in CLASSES},
                   "results": all_results, "per_spot_holdout": per_spot}, f, indent=2)
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = [(c, n) for c in cvs for n in feature_sets]
        w.writerow(["spot", "date", "file", "hs_m", "true_class"]
                   + [f"pred_{c}_{n}" for c, n in keys] + [f"pred_hs_{c}_{n}" for c, n in keys])
        for i, r in enumerate(rows):
            w.writerow([r["spot"], r["date"], r["file"], r["hs_m"], y_cls[i]]
                       + [preds[k][i] for k in keys]
                       + [round(float(preds[(c, n + "_hs")][i]), 2) for c, n in keys])

    # scatter: modelled vs predicted Hs for the best image model, per test
    for cv_name in cvs:
        res = all_results[cv_name]
        best = max(feature_sets, key=lambda n: res[n]["hs_corr"])
        ph = preds[(cv_name, best + "_hs")]
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        for s in spots:
            m = spot_of == s
            ax.scatter(y_hs[m], ph[m], s=8, alpha=0.6, label=s)
        lim = [0, max(y_hs.max(), ph.max()) * 1.05]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel="wave model Hs (m)", ylabel="predicted from image (m)",
               title=f"{best}, leave-one-{cv_name}-out: r = {res[best]['hs_corr']}")
        if len(spots) > 1:
            ax.legend(fontsize=7, markerscale=1.5)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"hs_scatter_{cv_name}.png"), dpi=120)
        plt.close(fig)

    print(f"\n{len(rows)} images from {len(spots)} spots, classes "
          + ", ".join(f"{c}={int((y_cls == c).sum())}" for c in CLASSES))
    print_table("Leave-one-YEAR-out (new days, known beaches)", all_results["year"])
    if "spot" in all_results:
        print_table("Leave-one-BEACH-out (beach never seen in training)", all_results["spot"])
        print(f"\nPer held-out beach (white+swell_nir | whitewater):")
        print(f"{'spot':<18}{'n':>5}{'bal_acc':>9}{'Hs r':>7}{'MAE':>7}  |{'bal_acc':>8}{'Hs r':>7}{'MAE':>7}")
        for s in spots:
            a, b = per_spot["white+swell_nir"][s], per_spot["whitewater"][s]
            print(f"{s:<18}{a['n']:>5}{a['balanced_accuracy']:>9}{a['hs_corr']:>7}{a['hs_mae_m']:>7}  |"
                  f"{b['balanced_accuracy']:>8}{b['hs_corr']:>7}{b['hs_mae_m']:>7}")


if __name__ == "__main__":
    main()
