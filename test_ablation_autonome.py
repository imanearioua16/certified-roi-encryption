# -*- coding: utf-8 -*-
"""
Étape 4 – Ablation : taille des tuiles et règle de protection d'une tuile.

Questions :
  (1) Quel est l'effet de la taille des tuiles b (8, 16, 32 pixels) sur le coût et l'exposition ?
  (2) La règle « une tuile est protégée dès qu'elle touche le masque dilaté » (règle de l'article)
      apporte-t-elle quelque chose par rapport à la règle de la majorité (TDS-SE) ?

Pour chaque volume de test, on calcule pour chaque marge r (0..40 mm), chaque b et chaque règle :
  - l'exposition : fraction de la lésion hors des tuiles protégées ;
  - le coût : fraction des pixels de l'image placés dans des tuiles protégées.
Puis on calibre la marge par contrôle de risque conforme (même procédure que l'étape 2,
avec repli sur le chiffrement complet), sur 200 découpages calibration/test.

Deux calibrations sont comparées :
  (A) sur le FNR du masque dilaté (Définition de l'article) ;
  (B) directement sur l'exposition de la règle considérée.

Script autonome : contient tout ce qu'il faut (pas besoin d'un autre fichier).
Usage (Kaggle) : !python test_ablation_tuiles.py --data_root /tmp/data
"""
import argparse
import glob
import os
import time

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

SEED = 0
N_TRAIN = 200
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
MODEL_DIR = "resultats_etape3b"
MODEL_PATHS = ["resultats_etape3b/unet_bon.pt", "resultats_etape2/unet2d_wt.pt"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_msd(root):
    task_dir = os.path.join(root, "Task01_BrainTumour")
    if os.path.isdir(os.path.join(task_dir, "imagesTr")):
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


def load_raw(img_path, lab_path):
    raw = np.asarray(nib.load(img_path).dataobj)                        # (H, W, Z, 4) brut
    raw = np.ascontiguousarray(np.transpose(raw, (2, 0, 1, 3)))         # (Z, H, W, 4)
    lab = np.transpose(np.asarray(nib.load(lab_path).dataobj), (2, 0, 1)) > 0
    return raw, lab


def normalise(raw):
    x = np.transpose(raw.astype(np.float32), (0, 3, 1, 2)).copy()       # (Z, 4, H, W)
    brain = x.max(axis=1) > 0
    for c in range(x.shape[1]):
        ch = x[:, c]
        nz = ch[brain]
        if nz.size:
            ch[brain] = (nz - nz.mean()) / (nz.std() + 1e-8)
        ch[~brain] = 0
    return x


def make_model():
    from monai.networks.nets import UNet
    return UNet(spatial_dims=2, in_channels=4, out_channels=1,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)


def train_model(cases, device, epochs=15, bs=32):
    from monai.losses import DiceCELoss
    rng = np.random.default_rng(SEED)
    xs, ys = [], []
    for ip, lp in cases:
        raw, y = load_raw(ip, lp)
        x = normalise(raw)
        brain = x.max(axis=1) > 0
        z_t = np.where(y.any(axis=(1, 2)))[0]
        z_e = np.where(brain.any(axis=(1, 2)) & ~y.any(axis=(1, 2)))[0]
        sel = list(rng.choice(z_t, min(16, len(z_t)), replace=False)) if len(z_t) else []
        sel += list(rng.choice(z_e, min(8, len(z_e)), replace=False)) if len(z_e) else []
        xs.append(x[sel].astype(np.float16)); ys.append(y[sel][:, None].astype(np.uint8))
    X, Y = np.concatenate(xs), np.concatenate(ys)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceCELoss(sigmoid=True)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        for b in range(0, len(perm), bs):
            idx = perm[b:b + bs]
            xb = torch.from_numpy(X[idx].astype(np.float32)).to(device)
            yb = torch.from_numpy(Y[idx].astype(np.float32)).to(device)
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        sched.step()
        print(f"  époque {ep + 1}/{epochs}")
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "unet_bon.pt"))
    return model


@torch.no_grad()


def segment(model, x, device, bs=32):
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        xb = torch.from_numpy(x[b:b + bs]).to(device)
        out.append((torch.sigmoid(model(xb)) > 0.5).squeeze(1).cpu().numpy())
    return np.concatenate(out)


OUT_DIR = "resultats_etape4"
TILE_SIZES = [8, 16, 32]
RULES = ["any", "majority"]
R_MAX = 40
R_GRID = np.arange(R_MAX + 1)
ALPHAS = [0.05, 0.02, 0.01]
N_SPLITS = 200
GCM_TAG = 16           # octets ajoutés par tuile (étiquette GCM)


def counts_le(thr, weights):
    """Pour chaque r de R_GRID : somme des poids des éléments dont le seuil est <= r."""
    k = np.ceil(np.minimum(thr, R_MAX + 1)).astype(int)            # r entier : thr <= r <=> ceil(thr) <= r
    k = np.clip(k, 0, R_MAX + 1)
    h = np.bincount(k, weights=weights, minlength=R_MAX + 2)
    return np.cumsum(h)[:R_MAX + 1]


def tile_thresholds(d, b):
    """Pour chaque tuile, la plus petite marge qui la protège, selon chaque règle.

    any      : la tuile est protégée si un de ses pixels est à distance <= r du masque
               -> seuil = min des distances dans la tuile ;
    majority : protégée si au moins la moitié de ses pixels (réels) sont à distance <= r
               -> seuil = k-ième plus petite distance, k = ceil(n/2).
    Retourne aussi, pour chaque pixel, l'indice de sa tuile, et le nombre de pixels réels par tuile.
    """
    Z, H, W = d.shape
    Hp, Wp = -(-H // b) * b, -(-W // b) * b
    dp = np.full((Z, Hp, Wp), np.inf, np.float32)
    dp[:, :H, :W] = d
    real = np.zeros((Z, Hp, Wp), bool)
    real[:, :H, :W] = True
    nh, nw = Hp // b, Wp // b
    blocks = dp.reshape(Z, nh, b, nw, b).transpose(0, 1, 3, 2, 4).reshape(Z, nh, nw, b * b)
    nreal = real.reshape(Z, nh, b, nw, b).sum(axis=(2, 4))
    thr_any = blocks.min(axis=-1)
    srt = np.sort(blocks, axis=-1)
    k = np.ceil(nreal / 2).astype(int) - 1
    thr_maj = np.take_along_axis(srt, k[..., None], axis=-1)[..., 0]
    tile_id = (np.arange(Z)[:, None, None] * nh * nw
               + (np.arange(H) // b)[None, :, None] * nw
               + (np.arange(W) // b)[None, None, :])
    return {"any": thr_any.ravel(), "majority": thr_maj.ravel()}, tile_id, nreal.ravel()


def crc(loss_cal, alpha):
    """Contrôle de risque conforme ; None = repli (chiffrement complet)."""
    n = loss_cal.shape[0]
    risk = n / (n + 1) * loss_cal.mean(axis=0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok[0]) if ok.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="/tmp/data")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()
    print("Appareil :", device)

    task_dir = download_msd(args.data_root)
    cases = list_cases(task_dir)
    order = np.random.default_rng(SEED).permutation(len(cases))
    eval_cases = [cases[i] for i in order[N_TRAIN:]]

    candidates = list(MODEL_PATHS) + sorted(glob.glob("/kaggle/input/**/unet_bon.pt", recursive=True))
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is not None:
        print("Modèle réutilisé :", path)
        model = make_model().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        print("Modèle introuvable : réentraînement (même protocole, 15 époques)")
        os.makedirs(MODEL_DIR, exist_ok=True)
        model = train_model([cases[i] for i in order[:N_TRAIN]], device)

    nV = len(eval_cases)
    fnr = np.zeros((nV, R_MAX + 1))
    expo = {(b, ru): np.zeros((nV, R_MAX + 1)) for b in TILE_SIZES for ru in RULES}
    cost = {(b, ru): np.zeros((nV, R_MAX + 1)) for b in TILE_SIZES for ru in RULES}
    itemsize = None
    t0 = time.time()
    for v, (ip, lp) in enumerate(eval_cases):
        raw, y = load_raw(ip, lp)
        itemsize = raw.dtype.itemsize * raw.shape[-1]
        pred = segment(model, normalise(raw), device)
        ny = y.sum()
        if not pred.any():                      # repli : tout est protégé
            for key in expo:
                cost[key][v] = 1.0
            continue
        d = distance_transform_edt(~pred).astype(np.float32)
        if ny:
            fnr[v] = 1 - counts_le(d[y], None) / ny
        npix = d.size
        for b in TILE_SIZES:
            thr, tile_id, nreal = tile_thresholds(d, b)
            lesion_tiles = tile_id[y]
            for ru in RULES:
                cost[(b, ru)][v] = counts_le(thr[ru], nreal.astype(float)) / npix
                if ny:
                    expo[(b, ru)][v] = 1 - counts_le(thr[ru][lesion_tiles], None) / ny
        if (v + 1) % 20 == 0:
            print(f"  {v + 1}/{nV} volumes ({time.time() - t0:.0f} s)")

    np.savez_compressed(os.path.join(OUT_DIR, "stats_ablation.npz"), fnr=fnr,
                        **{f"expo_{b}_{ru}": expo[(b, ru)] for b in TILE_SIZES for ru in RULES},
                        **{f"cost_{b}_{ru}": cost[(b, ru)] for b in TILE_SIZES for ru in RULES})

    # ---------------- calibration conforme sur 200 découpages
    rng = np.random.default_rng(SEED)
    splits = [rng.permutation(nV) for _ in range(N_SPLITS)]
    lines = ["Étape 4 – ablation : taille des tuiles et règle de protection",
             f"{nV} volumes de test, {N_SPLITS} découpages calibration/test (moitié/moitié)",
             "Exposition : fraction moyenne de la lésion hors des tuiles protégées (test)",
             "Coût : % des pixels de l'image chiffrés sous K_roi (test)",
             "Viol. : % des découpages où l'exposition moyenne de test dépasse alpha", ""]
    for calib_on in ["A_FNR", "B_exposition"]:
        lines.append(f"=== Calibration ({'A) sur le FNR du masque dilaté' if calib_on == 'A_FNR' else 'B) sur l exposition de la règle'}) ===")
        lines.append(f"{'alpha':>6} {'b':>3} {'règle':>9} {'r_med':>6} {'expo %':>8} {'coût %':>8} "
                     f"{'viol. %':>8} {'repli':>6}")
        for a in ALPHAS:
            for b in TILE_SIZES:
                for ru in RULES:
                    L = fnr if calib_on == "A_FNR" else expo[(b, ru)]
                    E, C = expo[(b, ru)], cost[(b, ru)]
                    ex, co, rr, fb = [], [], [], 0
                    for p in splits:
                        c, t = p[:nV // 2], p[nV // 2:]
                        ri = crc(L[c], a)
                        if ri is None:
                            fb += 1; ex.append(0.0); co.append(1.0); rr.append(np.inf); continue
                        ex.append(E[t, ri].mean()); co.append(C[t, ri].mean()); rr.append(ri)
                    ex = np.array(ex)
                    lines.append(f"{a:>6.2f} {b:>3d} {ru:>9} {np.median(rr):>6.1f} {ex.mean() * 100:>8.2f} "
                                 f"{np.mean(co) * 100:>8.2f} {np.mean(ex > a) * 100:>8.0f} {fb:>6d}")
            lines.append("")
    lines.append("=== Marge fixe 5 mm (sans calibration) ===")
    for b in TILE_SIZES:
        for ru in RULES:
            lines.append(f"b={b:>2d} {ru:>9} : exposition {expo[(b, ru)][:, 5].mean() * 100:.2f} % ; "
                         f"coût {cost[(b, ru)][:, 5].mean() * 100:.2f} %")
    lines.append("")
    lines.append("=== Surcoût de stockage (étiquettes GCM) et nombre de tuiles par coupe ===")
    for b in TILE_SIZES:
        n_t = (-(-240 // b)) ** 2
        lines.append(f"b={b:>2d} : {n_t:>4d} tuiles par coupe ; surcoût ~ {GCM_TAG / (b * b * itemsize) * 100:.2f} %")

    with open(os.path.join(OUT_DIR, "resume.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nRésultats enregistrés dans ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
