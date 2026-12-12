# -*- coding: utf-8 -*-
"""
Étape 5 – Comparaison avec les stratégies de l'état de l'art, sur les mêmes données.

Pour chaque scénario de l'étape 2c (référence, seuils 0.7 et 0.9, FLAIR absente, basse résolution),
on compare l'exposition de la lésion (fraction hors de la région chiffrée sous la clé ROI) et le coût
(fraction des pixels de l'image chiffrés sous la clé ROI) de :
  BOX x1.0   boîtes englobantes des composantes prédites, par coupe (Song et al. 2022)
  BOX x1.2   boîtes agrandies d'un facteur 1.2 autour de leur centre (Wang et al. 2024)
  BOX x1.5   boîtes agrandies d'un facteur 1.5
  FIXE 5 mm  dilatation fixe de 5 mm + tuiles 16x16 (Hu et al. 2026)
  MAJ 5 mm   dilatation fixe de 5 mm + tuiles 16x16, règle de la majorité (Sun et al. 2026)
  CONF a     notre schéma : marge calibrée (contrôle de risque conforme + repli), tuiles 16x16,
             a = 0.02 et 0.01 (200 découpages calibration/test)

Script autonome. Exécution (Kaggle, GPU + Internet) :
    !pip install -q monai nibabel
    !python test_comparaison_etat_art.py --data_root /tmp/data
Durée estimée : 45 à 60 min (téléchargement, réentraînement si besoin, 284 volumes x 3 variantes).
Sorties : ./resultats_etape5/ (resume.txt, stats_comparaison.npz)
"""

import os
import glob
import time
import argparse

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt, label, find_objects
import torch
import torch.nn.functional as F

SEED = 0
N_TRAIN = 200
R_MAX = 40
R_GRID = np.arange(0, R_MAX + 1)
TILE = 16
ALPHAS = [0.02, 0.01]
N_SPLITS = 200
FIXED_R = 5
BOX_FACTORS = [1.0, 1.2, 1.5]
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

OUT_DIR = "resultats_etape5"
GOOD_MODEL_PATHS = ["resultats_etape2/unet2d_wt.pt", "resultats_etape2c/unet_bon.pt",
                    "resultats_etape3b/unet_bon.pt", os.path.join(OUT_DIR, "unet_bon.pt")]

SCENARIOS = {
    "S0_reference":        ("normal", 0.5),
    "S1_seuil_0.7":        ("normal", 0.7),
    "S2_seuil_0.9":        ("normal", 0.9),
    "S3_sans_FLAIR":       ("sans_flair", 0.5),
    "S4_basse_resolution": ("basse_res", 0.5),
}


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Données
# ----------------------------------------------------------------------------
def download_msd(root):
    task_dir = os.path.join(root, "Task01_BrainTumour")
    if os.path.isdir(os.path.join(task_dir, "imagesTr")):
        print("Données déjà présentes dans", task_dir)
        return task_dir
    from monai.apps import download_and_extract
    os.makedirs(root, exist_ok=True)
    print("Téléchargement de MSD Task01_BrainTumour (~7 Go)…")
    download_and_extract(MSD_URL, os.path.join(root, "Task01_BrainTumour.tar"), root)
    return task_dir


def list_cases(task_dir):
    imgs = sorted(p for p in glob.glob(os.path.join(task_dir, "imagesTr", "*.nii.gz"))
                  if not os.path.basename(p).startswith("."))
    return [(p, os.path.join(task_dir, "labelsTr", os.path.basename(p))) for p in imgs
            if os.path.exists(os.path.join(task_dir, "labelsTr", os.path.basename(p)))]


def load_case(img_path, lab_path):
    img = np.asarray(nib.load(img_path).dataobj, dtype=np.float32)
    lab = np.asarray(nib.load(lab_path).dataobj)
    img = np.transpose(img, (2, 3, 0, 1))          # canal 0 = FLAIR, 1 = T1w, 2 = T1gd, 3 = T2w
    lab = np.transpose(lab, (2, 0, 1)) > 0
    brain = img.max(axis=1) > 0
    for c in range(img.shape[1]):
        ch = img[:, c]
        nz = ch[brain]
        if nz.size:
            ch[brain] = (nz - nz.mean()) / (nz.std() + 1e-8)
        ch[~brain] = 0
    return img, lab, brain


# ----------------------------------------------------------------------------
# Modèle
# ----------------------------------------------------------------------------
def make_model():
    from monai.networks.nets import UNet
    return UNet(spatial_dims=2, in_channels=4, out_channels=1,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)


def train_good_model(cases, device, epochs=15, bs=32, lr=1e-3):
    """Utilisé seulement si le modèle de l'étape 2 est introuvable (même recette)."""
    from monai.losses import DiceCELoss
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for ip, lp in cases:
        x, y, brain = load_case(ip, lp)
        z_t = np.where(y.any(axis=(1, 2)))[0]
        z_e = np.where(brain.any(axis=(1, 2)) & ~y.any(axis=(1, 2)))[0]
        sel = list(rng.choice(z_t, min(16, len(z_t)), replace=False)) if len(z_t) else []
        sel += list(rng.choice(z_e, min(8, len(z_e)), replace=False)) if len(z_e) else []
        xs.append(x[sel].astype(np.float16)); ys.append(y[sel][:, None].astype(np.uint8))
    X, Y = np.concatenate(xs), np.concatenate(ys)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceCELoss(sigmoid=True)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        for b in range(0, len(perm), bs):
            idx = perm[b:b + bs]
            xb = torch.from_numpy(X[idx].astype(np.float32)).to(device)
            yb = torch.from_numpy(Y[idx].astype(np.float32)).to(device)
            if rng.random() < 0.5:
                xb, yb = xb.flip(-1), yb.flip(-1)
            if rng.random() < 0.5:
                xb, yb = xb.flip(-2), yb.flip(-2)
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        sched.step()
        print(f"  époque {ep + 1}/{epochs}")
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "unet_bon.pt"))
    return model


def make_input(x, variant):
    if variant == "sans_flair":
        x = x.copy()
        x[:, 0] = 0.0
    return x


@torch.no_grad()
def predict_prob(model, x, device, variant, bs=32):
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[b:b + bs])).to(device)
        if variant == "basse_res":
            H, W = xb.shape[-2:]
            xb = F.interpolate(F.avg_pool2d(xb, 3, ceil_mode=True), size=(H, W),
                               mode="bilinear", align_corners=False)
        out.append(torch.sigmoid(model(xb)).squeeze(1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# Statistiques (identiques à l'étape 2b, vérifiées contre l'étape 2)
# ----------------------------------------------------------------------------
def counts_le(values, n_bins=R_MAX + 1):
    k = np.ceil(values)
    k = np.where(np.isfinite(k), np.clip(k, 0, n_bins), n_bins).astype(np.int64)
    return np.cumsum(np.bincount(k, minlength=n_bins + 1)[:n_bins])


def volume_stats(pred, gt):
    d = distance_transform_edt(~pred) if pred.any() else np.full(pred.shape, np.inf)
    dg = d[gt]
    n_gt = dg.size
    fnr = 1.0 - counts_le(dg) / max(n_gt, 1)
    prot = counts_le(d.ravel())
    Z, H, W = d.shape
    h, w = H // TILE * TILE, W // TILE * TILE
    tile_min = d[:, :h, :w].reshape(Z, h // TILE, TILE, w // TILE, TILE).min(axis=(2, 4))
    tiles = counts_le(tile_min.ravel())
    tp = n_gt - (dg > 0).sum()                       # voxels tumoraux prédits (distance 0)
    return dict(fnr=fnr, prot=prot, tiles=tiles, n_tiles_all=tile_min.size, n_gt=n_gt,
                n_pred=int(pred.sum()), tp=int(tp), pred_empty=not pred.any())


def crc_index(fnr_cal, alpha):
    n = fnr_cal.shape[0]
    risk = n / (n + 1) * fnr_cal.mean(axis=0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok[0]) if ok.size else None




def box_mask(pred, factor):
    """Boîtes englobantes (par coupe) des composantes 2D prédites, agrandies d'un facteur."""
    Z, H, W = pred.shape
    out = np.zeros_like(pred)
    st = np.ones((3, 3), bool)                     # 8-connexité
    for z in range(Z):
        if not pred[z].any():
            continue
        lab, n = label(pred[z], structure=st)
        for sl in find_objects(lab):
            r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
            cr, cc = (r0 + r1) / 2, (c0 + c1) / 2
            hr, hc = (r1 - r0) / 2 * factor, (c1 - c0) / 2 * factor
            a, b = int(np.floor(cr - hr)), int(np.ceil(cr + hr))
            c, d = int(np.floor(cc - hc)), int(np.ceil(cc + hc))
            out[z, max(a, 0):min(b, H), max(c, 0):min(d, W)] = True
    return out


def tile_stats(d, y, r):
    """Exposition et coût (pixels) pour une marge r, règles « au moindre pixel » et majorité."""
    Z, H, W = d.shape
    Hp, Wp = -(-H // TILE) * TILE, -(-W // TILE) * TILE
    dil = np.zeros((Z, Hp, Wp), bool)
    dil[:, :H, :W] = d <= r
    nh, nw = Hp // TILE, Wp // TILE
    blk = dil.reshape(Z, nh, TILE, nw, TILE)
    cnt = blk.sum(axis=(2, 4))
    real = np.zeros((Z, Hp, Wp), bool); real[:, :H, :W] = True
    nreal = real.reshape(Z, nh, TILE, nw, TILE).sum(axis=(2, 4))
    res = {}
    for rule, prot in (("any", cnt > 0), ("maj", cnt >= np.ceil(nreal / 2))):
        full = np.repeat(np.repeat(prot, TILE, axis=1), TILE, axis=2)[:, :H, :W]
        ny = y.sum()
        res[rule] = ((y & ~full).sum() / ny if ny else 0.0, full.mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/tmp/data")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    device = get_device()
    print("Appareil :", device)

    task_dir = download_msd(args.data_root)
    cases = list_cases(task_dir)
    order = np.random.default_rng(SEED).permutation(len(cases))
    train_cases = [cases[i] for i in order[:N_TRAIN]]
    eval_cases = [cases[i] for i in order[N_TRAIN:]]

    cand = GOOD_MODEL_PATHS + sorted(glob.glob("/kaggle/input/**/unet*.pt", recursive=True))
    good_path = next((p for p in cand if os.path.exists(p)), None)
    if good_path:
        print("Modèle réutilisé :", good_path)
        model = make_model().to(device)
        model.load_state_dict(torch.load(good_path, map_location=device))
    else:
        print("Modèle introuvable : réentraînement (même recette, 15 époques)")
        model = train_good_model(train_cases, device)

    nV = len(eval_cases)
    S = {s: {"fnr": np.zeros((nV, R_MAX + 1)), "tiles": np.zeros((nV, R_MAX + 1)),
             **{f"box{f}": np.zeros((nV, 2)) for f in BOX_FACTORS},
             "fix_any": np.zeros((nV, 2)), "fix_maj": np.zeros((nV, 2))} for s in SCENARIOS}
    variants = sorted({v for v, _ in SCENARIOS.values()})
    t0 = time.time()
    for i, (ip, lp) in enumerate(eval_cases):
        x, y, _ = load_case(ip, lp)
        probs = {v: predict_prob(model, make_input(x, v), device, v) for v in variants}
        ny = y.sum()
        for s, (v, thr) in SCENARIOS.items():
            pred = probs[v] > thr
            st = volume_stats(pred, y)
            S[s]["fnr"][i] = st["fnr"]
            S[s]["tiles"][i] = st["tiles"] / st["n_tiles_all"]
            for f in BOX_FACTORS:
                bm = box_mask(pred, f)
                S[s][f"box{f}"][i] = ((y & ~bm).sum() / ny if ny else 0.0, bm.mean())
            if pred.any():
                d = distance_transform_edt(~pred)
                ts = tile_stats(d, y, FIXED_R)
                S[s]["fix_any"][i] = ts["any"]; S[s]["fix_maj"][i] = ts["maj"]
            else:
                S[s]["fix_any"][i] = (1.0 if ny else 0.0, 0.0)
                S[s]["fix_maj"][i] = (1.0 if ny else 0.0, 0.0)
        if (i + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{nV} volumes (~{el / (i + 1) * (nV - i - 1) / 60:.0f} min restantes)")

    np.savez_compressed(os.path.join(OUT_DIR, "stats_comparaison.npz"),
                        **{f"{s}__{k}": v for s, d in S.items() for k, v in d.items()})

    rng = np.random.default_rng(SEED)
    splits = [rng.permutation(nV) for _ in range(N_SPLITS)]
    L = ["Étape 5 – comparaison avec les stratégies de l'état de l'art (mêmes données, mêmes scénarios)",
         f"{nV} volumes ; expo = % moyen de la lésion hors de la région chiffrée sous K_roi ;",
         "p95 = 95e percentile de l'exposition par volume ; coût = % des pixels de l'image chiffrés sous K_roi",
         "Pour les méthodes calibrées : moyenne sur les moitiés de test de 200 découpages ; viol. = % de",
         "découpages dont l'exposition moyenne de test dépasse alpha ; repli = nb de découpages en repli", ""]
    for s in SCENARIOS:
        D = S[s]
        L.append(f"=== {s} ===")
        L.append(f"{'méthode':<26}{'expo %':>8}{'p95 %':>8}{'coût %':>8}{'viol.':>7}{'repli':>7}")
        for name, key in [("Boîtes x1.0 (Song)", "box1.0"), ("Boîtes x1.2 (Wang)", "box1.2"),
                          ("Boîtes x1.5", "box1.5"), ("Fixe 5 mm, tuiles (Hu)", "fix_any"),
                          ("Fixe 5 mm, majorité (Sun)", "fix_maj")]:
            e, c = D[key][:, 0], D[key][:, 1]
            L.append(f"{name:<26}{e.mean() * 100:>8.2f}{np.percentile(e, 95) * 100:>8.1f}{c.mean() * 100:>8.2f}")
        for a in ALPHAS:
            ex, co, p95, fb = [], [], [], 0
            for p in splits:
                c_, t_ = p[:nV // 2], p[nV // 2:]
                ri = crc_index(D["fnr"][c_], a)
                if ri is None:
                    fb += 1; ex.append(0.0); co.append(1.0); p95.append(0.0); continue
                ex.append(D["fnr"][t_, ri].mean()); co.append(D["tiles"][t_, ri].mean())
                p95.append(np.percentile(D["fnr"][t_, ri], 95))
            ex = np.array(ex)
            L.append(f"{'Notre schéma, a=' + str(a):<26}{ex.mean() * 100:>8.2f}{np.mean(p95) * 100:>8.1f}"
                     f"{np.mean(co) * 100:>8.2f}{np.mean(ex > a) * 100:>6.0f}%{fb:>7d}")
        L.append("")
    L.append("Note : pour notre schéma, l'exposition indiquée est le FNR du masque dilaté, qui majore")
    L.append("l'exposition réelle (tuiles « au moindre pixel ») ; le coût est en tuiles (= pixels des tuiles).")
    with open(os.path.join(OUT_DIR, "resume.txt"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print(f"\nRésultats enregistrés dans ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
