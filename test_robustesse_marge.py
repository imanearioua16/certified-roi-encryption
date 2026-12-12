# -*- coding: utf-8 -*-
"""
Étape 2b – Une marge FIXE se transfère-t-elle ? Comparaison marge fixe vs marge conforme
quand le modèle ou les données changent (BraTS / MSD Task01_BrainTumour).

Hypothèse à démontrer :
    Une marge fixe (ex. 5 mm, Hu et al. 2026) peut suffire pour UN modèle sur UN jeu de
    données, mais elle n'a aucune garantie : si le modèle est moins bon ou si les images
    viennent d'un autre « site », la part de tumeur laissée en clair dépasse la cible.
    La marge conforme, recalibrée sur des données du même contexte, respecte la cible
    E[FNR] <= alpha dans tous les cas, en s'agrandissant seulement quand c'est nécessaire.

Quatre configurations, évaluées sur les MÊMES 284 volumes (jamais vus à l'entraînement) :
    C1  bon modèle          : U-Net 2D, 4 modalités, 15 époques (réutilise unet2d_wt.pt s'il existe)
    C2  modèle faible       : U-Net 2D, 4 modalités, 3 époques
    C3  modèle FLAIR seul   : U-Net 2D, 1 modalité (FLAIR), 5 époques
    C4  autre « site »      : bon modèle, images perturbées au test (contraste, décalage, bruit),
                              pour simuler un autre scanner / hôpital

Sorties (dossier ./resultats_etape2b) : resume.txt, resultats.csv, figure_robustesse.png,
stats_robustesse.npz (toutes les mesures par volume, pour réanalyse sans relancer).

Exécution (Kaggle, GPU + Internet activés) :
    !pip install -q monai nibabel
    !python test_robustesse_marge.py --data_root /tmp/data
Durée estimée : ~1 h si les données sont déjà dans /tmp/data, ~1 h 20 sinon.
"""

import os
import glob
import json
import time
import argparse

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
import torch

SEED = 0
N_TRAIN = 200
R_MAX = 40                      # marges 0..40 mm (MSD est à 1 mm isotrope)
R_GRID = np.arange(0, R_MAX + 1)
TILE = 16
ALPHAS = [0.05, 0.02, 0.01]
FIXED_RS = [3, 5, 8]            # marges fixes comparées (5 mm = Hu et al., 2026)
N_SPLITS = 200
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

OUT_DIR = "resultats_etape2b"
GOOD_MODEL_PATHS = ["resultats_etape2/unet2d_wt.pt", os.path.join(OUT_DIR, "unet_bon.pt")]
STATS_PATH = os.path.join(OUT_DIR, "stats_robustesse.npz")

CONFIGS = {
    "C1_bon_modele":     dict(channels=[0, 1, 2, 3], epochs=15, shift=False),
    "C2_modele_faible":  dict(channels=[0, 1, 2, 3], epochs=3,  shift=False),
    "C3_FLAIR_seul":     dict(channels=[0],          epochs=5,  shift=False),
    "C4_autre_site":     dict(channels=[0, 1, 2, 3], epochs=15, shift=True),   # = modèle C1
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
    """x (Z, 4, H, W) normalisé par canal dans le cerveau ; y tumeur entière ; brain."""
    img = np.asarray(nib.load(img_path).dataobj, dtype=np.float32)
    lab = np.asarray(nib.load(lab_path).dataobj)
    img = np.transpose(img, (2, 3, 0, 1))          # MSD : canal 0 = FLAIR, 1 = T1w, 2 = T1gd, 3 = T2w
    lab = np.transpose(lab, (2, 0, 1)) > 0
    brain = img.max(axis=1) > 0
    for c in range(img.shape[1]):
        ch = img[:, c]
        nz = ch[brain]
        if nz.size:
            ch[brain] = (nz - nz.mean()) / (nz.std() + 1e-8)
        ch[~brain] = 0
    return img, lab, brain


def site_shift(x, brain, rng):
    """Simule un autre scanner : contraste et décalage différents par modalité + bruit."""
    x = x.copy()
    for c in range(x.shape[1]):
        a = rng.uniform(0.6, 0.8)          # contraste réduit
        b = rng.uniform(0.3, 0.6)          # décalage d'intensité
        ch = x[:, c]
        ch[brain] = a * ch[brain] + b + rng.normal(0, 0.35, size=int(brain.sum()))
    return x


# ----------------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------------
def make_model(in_ch):
    from monai.networks.nets import UNet
    return UNet(spatial_dims=2, in_channels=in_ch, out_channels=1,
                channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2)


def build_train_slices(cases, rng, n_tumor=16, n_empty=8):
    xs, ys = [], []
    for i, (ip, lp) in enumerate(cases):
        x, y, brain = load_case(ip, lp)
        z_t = np.where(y.any(axis=(1, 2)))[0]
        z_e = np.where(brain.any(axis=(1, 2)) & ~y.any(axis=(1, 2)))[0]
        sel = list(rng.choice(z_t, min(n_tumor, len(z_t)), replace=False)) if len(z_t) else []
        sel += list(rng.choice(z_e, min(n_empty, len(z_e)), replace=False)) if len(z_e) else []
        xs.append(x[sel].astype(np.float16))
        ys.append(y[sel][:, None].astype(np.uint8))
        if (i + 1) % 50 == 0:
            print(f"  coupes d'entraînement : {i + 1}/{len(cases)} volumes")
    return np.concatenate(xs), np.concatenate(ys)


def train(X, Y, channels, epochs, device, name, bs=32, lr=1e-3):
    from monai.losses import DiceCELoss
    rng = np.random.default_rng(SEED)
    model = make_model(len(channels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceCELoss(sigmoid=True)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot, t0 = 0.0, time.time()
        for b in range(0, len(perm), bs):
            idx = np.sort(perm[b:b + bs])
            xb = torch.from_numpy(X[idx][:, channels].astype(np.float32)).to(device)
            yb = torch.from_numpy(Y[idx].astype(np.float32)).to(device)
            if rng.random() < 0.5:
                xb, yb = xb.flip(-1), yb.flip(-1)
            if rng.random() < 0.5:
                xb, yb = xb.flip(-2), yb.flip(-2)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        print(f"  [{name}] époque {ep + 1}/{epochs}  perte={tot / len(X):.4f}  ({time.time() - t0:.0f}s)")
    return model


@torch.no_grad()
def predict(model, x, device, bs=32):
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[b:b + bs])).to(device)
        out.append((torch.sigmoid(model(xb)) > 0.5).squeeze(1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# Statistiques par volume (rapide : un seul passage par histogrammes)
# ----------------------------------------------------------------------------
def counts_le(values, n_bins=R_MAX + 1):
    """Pour chaque r entier de 0 à R_MAX : nombre de valeurs <= r.
    Exact car, r étant entier, (d <= r)  <=>  (ceil(d) <= r)."""
    k = np.ceil(values)
    k = np.where(np.isfinite(k), np.clip(k, 0, n_bins), n_bins).astype(np.int64)
    return np.cumsum(np.bincount(k, minlength=n_bins + 1)[:n_bins])


def volume_stats(pred, gt):
    if pred.any():
        d = distance_transform_edt(~pred)
    else:
        d = np.full(pred.shape, np.inf)
    dg = d[gt]
    n_gt = dg.size
    fnr = 1.0 - counts_le(dg) / max(n_gt, 1)
    prot = counts_le(d.ravel())
    Z, H, W = d.shape
    h, w = H // TILE * TILE, W // TILE * TILE
    tile_min = d[:, :h, :w].reshape(Z, h // TILE, TILE, w // TILE, TILE).min(axis=(2, 4))
    tiles = counts_le(tile_min.ravel())
    n_tiles_all = tile_min.size
    s_full = float(dg.max()) if n_gt else 0.0
    return fnr, prot, tiles, n_tiles_all, n_gt, s_full


# ----------------------------------------------------------------------------
# Calibration et évaluation
# ----------------------------------------------------------------------------
def crc_index(fnr_cal, alpha):
    n = fnr_cal.shape[0]
    risk = n / (n + 1) * fnr_cal.mean(axis=0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok[0]) if ok.size else None          # None -> repli : chiffrer toute l'image


def analyse(name, S, rng):
    fnr, tiles_pct = S["fnr"], S["tiles"] / S["n_tiles_all"][:, None] * 100
    n = fnr.shape[0]
    rows, lines = [], [f"\n##### {name} #####",
                       f"FNR moyen sans marge (U-Net brut) = {fnr[:, 0].mean():.4f}"]
    splits = [rng.permutation(n) for _ in range(N_SPLITS)]

    for r in FIXED_RS:
        t_fnr = [fnr[p[n // 2:], r].mean() for p in splits]
        t_cost = [tiles_pct[p[n // 2:], r].mean() for p in splits]
        row = dict(config=name, methode=f"marge fixe {r} mm", marge_mediane_mm=r,
                   FNR_test_moyen=float(np.mean(t_fnr)),
                   FNR_image_p95=float(np.percentile(fnr[:, r], 95)),
                   pct_tuiles_image=float(np.mean(t_cost)), garantie="non")
        for a in ALPHAS:
            row[f"respecte_alpha_{a}"] = bool(np.mean(t_fnr) <= a)
        rows.append(row)

    for a in ALPHAS:
        t_fnr, t_cost, radii, fallback = [], [], [], 0
        for p in splits:
            cal, test = p[: n // 2], p[n // 2:]
            ri = crc_index(fnr[cal], a)
            if ri is None:
                fallback += 1
                t_fnr.append(0.0); t_cost.append(100.0); radii.append(np.inf)
                continue
            t_fnr.append(fnr[test, ri].mean()); t_cost.append(tiles_pct[test, ri].mean())
            radii.append(R_GRID[ri])
        med_r = float(np.median(radii))
        r_p95 = int(min(med_r, R_MAX)) if np.isfinite(med_r) else R_MAX
        row = dict(config=name, methode=f"conforme alpha={a}", marge_mediane_mm=med_r,
                   FNR_test_moyen=float(np.mean(t_fnr)),
                   FNR_image_p95=float(np.percentile(fnr[:, r_p95], 95)),
                   pct_tuiles_image=float(np.mean(t_cost)), garantie=f"E[FNR]<={a}",
                   replis=fallback)
        for b in ALPHAS:
            row[f"respecte_alpha_{b}"] = bool(np.mean(t_fnr) <= b)
        rows.append(row)

    for row in rows:
        lines.append(f"{row['methode']:<22} marge={row['marge_mediane_mm']:>5} mm | "
                     f"FNR test moyen={row['FNR_test_moyen']:.4f} | "
                     f"FNR image p95={row['FNR_image_p95']:.4f} | "
                     f"tuiles image chiffrées={row['pct_tuiles_image']:.1f} %"
                     + (f" | replis={row['replis']}/{N_SPLITS}" if "replis" in row else ""))
    return rows, lines


def make_figure(all_stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for name, S in all_stats.items():
        ax1.plot(R_GRID, S["fnr"].mean(axis=0), "o-", ms=2, label=name)
        ax2.plot(R_GRID, (S["tiles"] / S["n_tiles_all"][:, None]).mean(axis=0) * 100,
                 "o-", ms=2, label=name)
    for a in ALPHAS:
        ax1.axhline(a, ls=":", lw=0.8, color="grey")
    ax1.axvline(5, ls="--", lw=0.8, color="black")
    ax1.text(5.3, 0.2, "5 mm (Hu et al.)", fontsize=7)
    ax1.set_yscale("log"); ax1.set_xlabel("Marge r (mm)"); ax1.set_ylabel("FNR moyen")
    ax1.set_title("Part de tumeur hors zone chiffrée", fontsize=9)
    ax2.set_xlabel("Marge r (mm)"); ax2.set_ylabel("% des tuiles de l'image chiffrées")
    ax2.set_title("Coût", fontsize=9)
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure_robustesse.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    device = get_device()
    print("Appareil :", device)

    if os.path.exists(STATS_PATH):
        print("Statistiques déjà calculées, chargement de", STATS_PATH)
        raw = dict(np.load(STATS_PATH))
        all_stats = {c: {k.split("__", 1)[1]: v for k, v in raw.items() if k.startswith(c + "__")}
                     for c in CONFIGS}
    else:
        task_dir = download_msd(args.data_root)
        cases = list_cases(task_dir)
        rng = np.random.default_rng(SEED)
        order = rng.permutation(len(cases))          # même découpage que l'étape 2
        train_cases = [cases[i] for i in order[:N_TRAIN]]
        eval_cases = [cases[i] for i in order[N_TRAIN:]]
        print(f"{len(cases)} volumes : {len(train_cases)} entraînement, {len(eval_cases)} évaluation")

        # --- modèles
        models = {}
        good_path = next((p for p in GOOD_MODEL_PATHS if os.path.exists(p)), None)
        need_training = good_path is None or any(c != "C1_bon_modele" and not cfg["shift"]
                                                 for c, cfg in CONFIGS.items())
        X = Y = None
        if need_training:
            X, Y = build_train_slices(train_cases, np.random.default_rng(SEED))
        if good_path:
            print("Bon modèle réutilisé :", good_path)
            m = make_model(4).to(device)
            m.load_state_dict(torch.load(good_path, map_location=device))
        else:
            m = train(X, Y, [0, 1, 2, 3], 15, device, "C1_bon_modele")
            torch.save(m.state_dict(), GOOD_MODEL_PATHS[1])
        models["C1_bon_modele"] = models["C4_autre_site"] = m
        for c, cfg in CONFIGS.items():
            if c in models:
                continue
            models[c] = train(X, Y, cfg["channels"], cfg["epochs"], device, c)
        del X, Y

        # --- statistiques : chaque volume est chargé une seule fois pour les 4 configurations
        acc = {c: {k: [] for k in ["fnr", "prot", "tiles", "n_tiles_all", "n_gt", "s_full"]}
               for c in CONFIGS}
        shift_rng = np.random.default_rng(SEED + 1)
        t0 = time.time()
        for i, (ip, lp) in enumerate(eval_cases):
            x, y, brain = load_case(ip, lp)
            x_shift = site_shift(x, brain, shift_rng)
            for c, cfg in CONFIGS.items():
                xin = (x_shift if cfg["shift"] else x)[:, cfg["channels"]]
                pred = predict(models[c], xin, device)
                for k, v in zip(acc[c], volume_stats(pred, y)):
                    acc[c][k].append(v)
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  statistiques : {i + 1}/{len(eval_cases)} volumes "
                      f"(~{el / (i + 1) * (len(eval_cases) - i - 1) / 60:.0f} min restantes)")
        all_stats = {c: {k: np.array(v) for k, v in d.items()} for c, d in acc.items()}
        np.savez(STATS_PATH, **{f"{c}__{k}": v for c, d in all_stats.items() for k, v in d.items()})

    rng = np.random.default_rng(SEED)
    all_rows, all_lines = [], ["Étape 2b – marge fixe vs marge conforme selon le modèle et le site",
                               f"Calibration = moitié des volumes, test = autre moitié, {N_SPLITS} découpages"]
    for c in CONFIGS:
        rows, lines = analyse(c, all_stats[c], rng)
        all_rows += rows
        all_lines += lines

    all_lines.append("\n##### Synthèse : la marge fixe de 5 mm respecte-t-elle la cible ? #####")
    for a in ALPHAS:
        ok_fixed = [r["config"] for r in all_rows
                    if r["methode"] == "marge fixe 5 mm" and r[f"respecte_alpha_{a}"]]
        ok_conf = [r["config"] for r in all_rows
                   if r["methode"] == f"conforme alpha={a}" and r[f"respecte_alpha_{a}"]]
        all_lines.append(f"alpha={a}: marge fixe 5 mm OK pour {len(ok_fixed)}/4 configurations {ok_fixed} ; "
                         f"marge conforme OK pour {len(ok_conf)}/4 {ok_conf}")

    make_figure(all_stats)
    import csv
    keys = []
    for r in all_rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT_DIR, "resultats.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(all_rows)
    with open(os.path.join(OUT_DIR, "resume.txt"), "w") as f:
        f.write("\n".join(all_lines))
    print("\n".join(all_lines))
    print(f"\nRésultats enregistrés dans ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
