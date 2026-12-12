# -*- coding: utf-8 -*-
"""
Étape 2c – Scénarios de SOUS-segmentation : la marge fixe échoue-t-elle quand le modèle
rate des morceaux de tumeur ? (BraTS / MSD Task01_BrainTumour)

Le bon modèle de l'étape 2 (U-Net 2D, 4 modalités) est réutilisé SANS réentraînement,
dans cinq conditions d'utilisation, sur les mêmes 284 volumes :
    S0_reference         seuil 0.5, images normales                    (référence = étape 2)
    S1_seuil_0.7         seuil de décision plus strict                 (modèle réglé pour la précision)
    S2_seuil_0.9         seuil encore plus strict
    S3_sans_FLAIR        séquence FLAIR absente (mise à zéro)          (protocole d'acquisition incomplet)
    S4_basse_resolution  images sous-échantillonnées x3 puis remises à l'échelle (ancien scanner)

Pour chaque scénario : marges fixes 3 / 5 / 8 mm contre marge conforme (alpha = 5 %, 2 %, 1 %).
On mesure aussi la marge fixe « idéale » qu'il aurait fallu connaître à l'avance pour chaque
scénario : si elle varie beaucoup, aucune marge fixe unique ne convient partout.

Exécution (Kaggle, GPU + Internet) :
    !pip install -q monai nibabel
    !python test_sous_segmentation.py --data_root /tmp/data
Durée estimée : ~50 min si les données et le modèle de l'étape 2 sont présents.
Sorties : ./resultats_etape2c/ (resume.txt, resultats.csv, figure_sous_segmentation.png,
stats_sous_segmentation.npz)
"""

import os
import glob
import time
import argparse

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F

SEED = 0
N_TRAIN = 200
R_MAX = 40
R_GRID = np.arange(0, R_MAX + 1)
TILE = 16
ALPHAS = [0.05, 0.02, 0.01]
FIXED_RS = [3, 5, 8]
N_SPLITS = 200
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

OUT_DIR = "resultats_etape2c"
GOOD_MODEL_PATHS = ["resultats_etape2/unet2d_wt.pt", "resultats_etape2b/unet_bon.pt",
                    os.path.join(OUT_DIR, "unet_bon.pt")]
STATS_PATH = os.path.join(OUT_DIR, "stats_sous_segmentation.npz")

# (variante d'entrée, seuil)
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
    torch.save(model.state_dict(), GOOD_MODEL_PATHS[-1])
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


def analyse(name, S, rng):
    fnr = S["fnr"]
    tiles_pct = S["tiles"] / S["n_tiles_all"][:, None] * 100
    n = fnr.shape[0]
    rappel = np.median(S["tp"] / np.maximum(S["n_gt"], 1))
    precision = np.median(S["tp"] / np.maximum(S["n_pred"], 1))
    lines = [f"\n##### {name} #####",
             f"Rappel médian = {rappel:.3f} | précision médiane = {precision:.3f} | "
             f"FNR moyen sans marge = {fnr[:, 0].mean():.4f} | "
             f"volumes sans détection = {int(S['pred_empty'].sum())}"]
    splits = [rng.permutation(n) for _ in range(N_SPLITS)]
    rows = []

    for r in FIXED_RS:
        t_fnr = np.array([fnr[p[n // 2:], r].mean() for p in splits])
        t_cost = np.mean([tiles_pct[p[n // 2:], r].mean() for p in splits])
        row = dict(scenario=name, methode=f"marge fixe {r} mm", marge_mediane_mm=r,
                   FNR_test_moyen=float(t_fnr.mean()), pct_tuiles_image=float(t_cost),
                   garantie="non")
        for a in ALPHAS:
            row[f"respecte_{a}"] = bool(t_fnr.mean() <= a)
        rows.append(row)

    for a in ALPHAS:
        t_fnr, t_cost, radii, fallback = [], [], [], 0
        for p in splits:
            cal, test = p[: n // 2], p[n // 2:]
            ri = crc_index(fnr[cal], a)
            if ri is None:
                fallback += 1
                t_fnr.append(0.0); t_cost.append(100.0); radii.append(np.inf)
            else:
                t_fnr.append(fnr[test, ri].mean()); t_cost.append(tiles_pct[test, ri].mean())
                radii.append(R_GRID[ri])
        row = dict(scenario=name, methode=f"conforme alpha={a}",
                   marge_mediane_mm=float(np.median(radii)),
                   FNR_test_moyen=float(np.mean(t_fnr)), pct_tuiles_image=float(np.mean(t_cost)),
                   garantie=f"E[FNR]<={a}", replis=fallback)
        for b in ALPHAS:
            row[f"respecte_{b}"] = bool(np.mean(t_fnr) <= b)
        rows.append(row)

    # marge fixe « idéale » (oracle, connue seulement a posteriori) pour chaque alpha
    oracle = {}
    for a in ALPHAS:
        ok = np.where(fnr.mean(axis=0) <= a)[0]
        oracle[a] = int(R_GRID[ok[0]]) if ok.size else None
    for row in rows:
        lines.append(f"{row['methode']:<22} marge={row['marge_mediane_mm']:>5} mm | "
                     f"FNR test moyen={row['FNR_test_moyen']:.4f} | "
                     f"tuiles image chiffrées={row['pct_tuiles_image']:.1f} %"
                     + (f" | replis={row['replis']}/{N_SPLITS}" if "replis" in row else ""))
    lines.append("Marge fixe idéale a posteriori : "
                 + " ; ".join(f"alpha={a} -> {oracle[a]} mm" for a in ALPHAS))
    return rows, lines, oracle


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
    ax1.text(5.3, 0.3, "5 mm (Hu et al.)", fontsize=7)
    ax1.set_yscale("log"); ax1.set_xlim(0, 25)
    ax1.set_xlabel("Marge r (mm)"); ax1.set_ylabel("FNR moyen")
    ax1.set_title("Part de tumeur hors zone chiffrée", fontsize=9)
    ax2.set_xlim(0, 25)
    ax2.set_xlabel("Marge r (mm)"); ax2.set_ylabel("% des tuiles de l'image chiffrées")
    ax2.set_title("Coût", fontsize=9)
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure_sous_segmentation.png"), dpi=150)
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
        all_stats = {s: {k.split("__", 1)[1]: v for k, v in raw.items() if k.startswith(s + "__")}
                     for s in SCENARIOS}
    else:
        task_dir = download_msd(args.data_root)
        cases = list_cases(task_dir)
        order = np.random.default_rng(SEED).permutation(len(cases))     # même découpage qu'à l'étape 2
        train_cases = [cases[i] for i in order[:N_TRAIN]]
        eval_cases = [cases[i] for i in order[N_TRAIN:]]

        good_path = next((p for p in GOOD_MODEL_PATHS if os.path.exists(p)), None)
        if good_path:
            print("Bon modèle réutilisé :", good_path)
            model = make_model().to(device)
            model.load_state_dict(torch.load(good_path, map_location=device))
        else:
            print("Modèle de l'étape 2 introuvable : réentraînement (même recette, ~15 min)")
            model = train_good_model(train_cases, device)

        variants = sorted({v for v, _ in SCENARIOS.values()})
        acc = {s: {} for s in SCENARIOS}
        t0 = time.time()
        for i, (ip, lp) in enumerate(eval_cases):
            x, y, _ = load_case(ip, lp)
            probs = {v: predict_prob(model, make_input(x, v), device, v) for v in variants}
            for s, (v, thr) in SCENARIOS.items():
                st = volume_stats(probs[v] > thr, y)
                for k, val in st.items():
                    acc[s].setdefault(k, []).append(val)
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  statistiques : {i + 1}/{len(eval_cases)} volumes "
                      f"(~{el / (i + 1) * (len(eval_cases) - i - 1) / 60:.0f} min restantes)")
        all_stats = {s: {k: np.array(v) for k, v in d.items()} for s, d in acc.items()}
        np.savez(STATS_PATH, **{f"{s}__{k}": v for s, d in all_stats.items() for k, v in d.items()})

    rng = np.random.default_rng(SEED)
    all_rows, oracles = [], {}
    all_lines = ["Étape 2c – scénarios de sous-segmentation : marge fixe vs marge conforme",
                 f"Calibration = moitié des volumes, test = autre moitié, {N_SPLITS} découpages"]
    for s in SCENARIOS:
        rows, lines, oracle = analyse(s, all_stats[s], rng)
        all_rows += rows
        all_lines += lines
        oracles[s] = oracle

    all_lines.append("\n##### Synthèse #####")
    for a in ALPHAS:
        for r in FIXED_RS:
            fails = [row["scenario"] for row in all_rows
                     if row["methode"] == f"marge fixe {r} mm" and not row[f"respecte_{a}"]]
            all_lines.append(f"alpha={a}: marge fixe {r} mm ÉCHOUE dans {len(fails)}/{len(SCENARIOS)} "
                             f"scénarios {fails}")
        fails_c = [row["scenario"] for row in all_rows
                   if row["methode"] == f"conforme alpha={a}" and not row[f"respecte_{a}"]]
        all_lines.append(f"alpha={a}: marge conforme ÉCHOUE dans {len(fails_c)}/{len(SCENARIOS)} "
                         f"scénarios {fails_c}")
        vals = [oracles[s][a] for s in SCENARIOS if oracles[s][a] is not None]
        if vals:
            all_lines.append(f"alpha={a}: marge fixe idéale selon le scénario : de {min(vals)} à "
                             f"{max(vals)} mm  ->  {dict((s, oracles[s][a]) for s in SCENARIOS)}")

    make_figure(all_stats)
    import csv
    keys = []
    for row in all_rows:
        keys += [k for k in row if k not in keys]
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
