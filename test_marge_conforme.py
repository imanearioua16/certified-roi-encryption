# -*- coding: utf-8 -*-
"""
Étape 2 – Test de faisabilité de la marge conforme (BraTS / MSD Task01_BrainTumour)

Question testée :
    Une marge de dilatation calibrée de façon conforme garantit-elle que la
    proportion de voxels tumoraux laissés HORS de la zone chiffrée reste <= alpha,
    et à quel coût (surface / tuiles à chiffrer en plus) ?

Ce que fait le script :
    1. Télécharge MSD Task01_BrainTumour (BraTS, 484 IRM annotées), si absent.
    2. Sépare les volumes : 200 pour entraîner un U-Net 2D, 284 pour calibration + test.
    3. Entraîne un U-Net 2D (tumeur entière, 4 modalités) — ~15-25 min sur GPU Colab.
    4. Pour chaque volume de calibration/test : segmente, calcule la carte de distance
       au masque prédit, puis pour chaque marge r (0..40 mm) :
         - FNR(r)     = fraction des voxels tumoraux hors du masque dilaté de r
         - protégé(r) = nombre de voxels du masque dilaté
         - tuiles(r)  = nombre de tuiles 16x16 (par coupe) touchées par le masque dilaté
    5. Calibre la marge :
         (A) Conformal Risk Control  ->  E[FNR] <= alpha
         (B) Couverture totale       ->  P(tumeur entièrement couverte) >= 1 - delta
    6. Évalue sur le test + 200 découpages aléatoires calibration/test,
       compare aux bases : U-Net brut (r = 0) et dilatation fixe de 5 px (Hu et al., 2026).

Sorties (dossier ./resultats_etape2) : tableaux CSV, figures PNG, résumé texte.

Exécution conseillée : Google Colab avec GPU (Exécution > Modifier le type d'exécution > GPU T4).
    !pip install -q monai nibabel
    !python test_marge_conforme.py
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
import torch.nn.functional as F

# ----------------------------------------------------------------------------
# Paramètres
# ----------------------------------------------------------------------------
SEED = 0
N_TRAIN = 200                  # volumes pour entraîner le U-Net (jamais réutilisés)
R_GRID = np.arange(0, 41)      # marges candidates, en voxels (= mm, MSD est à 1 mm iso)
TILE = 16                      # taille des tuiles (16x16 pixels par coupe)
ALPHAS = [0.10, 0.05, 0.01]    # niveaux de risque pour E[FNR]
DELTAS = [0.10, 0.05]          # niveaux pour la couverture totale
FIXED_R = 5                    # base de comparaison : dilatation fixe (Hu et al., 2026)
N_SPLITS = 200                 # découpages aléatoires calibration/test
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"

OUT_DIR = "resultats_etape2"
MODEL_PATH = os.path.join(OUT_DIR, "unet2d_wt.pt")
STATS_PATH = os.path.join(OUT_DIR, "stats_par_volume.npz")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# 1. Données
# ----------------------------------------------------------------------------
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
    cases = []
    for p in imgs:
        lab = os.path.join(task_dir, "labelsTr", os.path.basename(p))
        if os.path.exists(lab):
            cases.append((p, lab))
    return cases


def load_case(img_path, lab_path):
    """Retourne x (Z, 4, H, W) float32 normalisé, y (Z, H, W) bool (tumeur entière), brain (Z,H,W) bool."""
    img = np.asarray(nib.load(img_path).dataobj, dtype=np.float32)   # (H, W, Z, 4)
    lab = np.asarray(nib.load(lab_path).dataobj)                       # (H, W, Z)
    img = np.transpose(img, (2, 3, 0, 1))                              # (Z, 4, H, W)
    lab = np.transpose(lab, (2, 0, 1)) > 0                             # tumeur entière
    brain = img.max(axis=1) > 0
    for c in range(img.shape[1]):
        ch = img[:, c]
        nz = ch[brain]
        if nz.size:
            ch[brain] = (nz - nz.mean()) / (nz.std() + 1e-8)
        ch[~brain] = 0
    return img, lab, brain


# ----------------------------------------------------------------------------
# 2. U-Net 2D
# ----------------------------------------------------------------------------
def make_model():
    from monai.networks.nets import UNet
    return UNet(spatial_dims=2, in_channels=4, out_channels=1,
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
        if (i + 1) % 25 == 0:
            print(f"  coupes d'entraînement : {i + 1}/{len(cases)} volumes chargés")
    return np.concatenate(xs), np.concatenate(ys)


def train_unet(cases, device, epochs=15, bs=32, lr=1e-3):
    from monai.losses import DiceCELoss
    rng = np.random.default_rng(SEED)
    X, Y = build_train_slices(cases, rng)
    print(f"Entraînement sur {len(X)} coupes")
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = DiceCELoss(sigmoid=True)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(X))
        tot, t0 = 0.0, time.time()
        for b in range(0, len(perm), bs):
            idx = perm[b:b + bs]
            xb = torch.from_numpy(X[idx].astype(np.float32)).to(device)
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
        print(f"  époque {ep + 1}/{epochs}  perte={tot / len(X):.4f}  ({time.time() - t0:.0f}s)")
    torch.save(model.state_dict(), MODEL_PATH)
    return model


@torch.no_grad()
def predict_volume(model, x, device, bs=32):
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        xb = torch.from_numpy(x[b:b + bs]).to(device)
        out.append((torch.sigmoid(model(xb)) > 0.5).squeeze(1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------
# 3. Statistiques par volume pour toute la grille de marges
# ----------------------------------------------------------------------------
def tiles_touched(mask):
    """Nombre de tuiles TILE x TILE (par coupe) qui contiennent au moins un voxel du masque."""
    Z, H, W = mask.shape
    h, w = H // TILE * TILE, W // TILE * TILE
    m = mask[:, :h, :w].reshape(Z, h // TILE, TILE, w // TILE, TILE)
    return int(m.any(axis=(2, 4)).sum())


def volume_stats(pred, gt, brain):
    if pred.any():
        d = distance_transform_edt(~pred)          # distance au voxel prédit le plus proche
    else:
        d = np.full(pred.shape, np.inf)            # rien de détecté : aucune marge ne suffit
    dg = d[gt]
    n_gt = dg.size
    fnr = np.array([(dg > r).mean() if n_gt else 0.0 for r in R_GRID])
    prot = np.array([int((d <= r).sum()) for r in R_GRID])
    tiles = np.array([tiles_touched(d <= r) for r in R_GRID])
    s_full = float(dg.max()) if n_gt else 0.0      # marge minimale pour couvrir toute la tumeur
    return dict(fnr=fnr, prot=prot, tiles=tiles, s_full=s_full, n_gt=n_gt,
                n_brain=int(brain.sum()), n_vox=int(brain.size),
                n_tiles_brain=tiles_touched(brain), n_tiles_all=tiles_touched(np.ones_like(brain)),
                pred_empty=not pred.any())


def collect_stats(model, cases, device):
    keys = None
    acc = {}
    for i, (ip, lp) in enumerate(cases):
        x, y, brain = load_case(ip, lp)
        pred = predict_volume(model, x, device)
        st = volume_stats(pred, y, brain)
        if keys is None:
            keys = list(st.keys())
            acc = {k: [] for k in keys}
        for k in keys:
            acc[k].append(st[k])
        if (i + 1) % 20 == 0:
            print(f"  statistiques : {i + 1}/{len(cases)} volumes")
    stats = {k: np.array(v) for k, v in acc.items()}
    np.savez(STATS_PATH, **stats)
    return stats


# ----------------------------------------------------------------------------
# 4. Calibration conforme
# ----------------------------------------------------------------------------
def crc_radius(fnr_cal, alpha):
    """Conformal Risk Control (Angelopoulos et al.) : plus petite marge r telle que
    n/(n+1) * moyenne(FNR_i(r)) + 1/(n+1) <= alpha  (perte bornée par 1, décroissante en r).
    Garantit E[FNR_test] <= alpha sous échangeabilité. Retourne l'indice dans R_GRID, ou None."""
    n = fnr_cal.shape[0]
    risk = n / (n + 1) * fnr_cal.mean(axis=0) + 1 / (n + 1)
    ok = np.where(risk <= alpha)[0]
    return int(ok[0]) if ok.size else None


def full_cover_radius(s_cal, delta):
    """Quantile conforme : marge qui couvre TOUTE la tumeur avec probabilité >= 1 - delta."""
    n = len(s_cal)
    k = int(np.ceil((n + 1) * (1 - delta)))
    if k > n:
        return np.inf
    return float(np.sort(s_cal)[k - 1])


def evaluate(stats, idx_test, ri):
    """Métriques sur les volumes de test pour la marge d'indice ri."""
    fnr = stats["fnr"][idx_test, ri]
    prot = stats["prot"][idx_test, ri]
    n_gt = stats["n_gt"][idx_test]
    return dict(
        marge_mm=int(R_GRID[ri]),
        FNR_moyen=float(fnr.mean()),
        pct_tumeurs_entierement_couvertes=float((fnr == 0).mean() * 100),
        FNR_pire_cas=float(fnr.max()),
        ratio_protege_sur_tumeur=float(np.median(prot / np.maximum(n_gt, 1))),
        pct_cerveau_protege=float(np.mean(prot / stats["n_brain"][idx_test]) * 100),
        pct_tuiles_cerveau_chiffrees=float(np.mean(stats["tiles"][idx_test, ri]
                                                   / stats["n_tiles_brain"][idx_test]) * 100),
        pct_tuiles_image_chiffrees=float(np.mean(stats["tiles"][idx_test, ri]
                                                 / stats["n_tiles_all"][idx_test]) * 100),
    )


def run_calibration(stats):
    rng = np.random.default_rng(SEED)
    n = len(stats["n_gt"])
    lines, rows = [], []

    # --- Découpage principal : moitié calibration / moitié test
    perm = rng.permutation(n)
    cal, test = perm[: n // 2], perm[n // 2:]
    lines.append(f"Volumes : {n} (calibration {len(cal)}, test {len(test)})")
    lines.append(f"Volumes sans aucune détection : {int(stats['pred_empty'].sum())}")

    lines.append("\n=== Bases de comparaison (test) ===")
    for name, r in [("U-Net brut (r = 0)", 0), (f"Dilatation fixe r = {FIXED_R} (Hu et al.)", FIXED_R)]:
        ev = evaluate(stats, test, r)
        rows.append(dict(methode=name, **ev))
        lines.append(f"{name}: {json.dumps(ev, ensure_ascii=False)}")

    lines.append("\n=== (A) Conformal Risk Control : E[FNR] <= alpha ===")
    for a in ALPHAS:
        ri = crc_radius(stats["fnr"][cal], a)
        if ri is None:
            lines.append(f"alpha={a}: aucune marge <= {R_GRID[-1]} mm ne suffit -> repli : "
                         f"chiffrement de toute l'image (FNR = 0, 100 % des tuiles)")
            continue
        ev = evaluate(stats, test, ri)
        rows.append(dict(methode=f"CRC alpha={a}", **ev))
        lines.append(f"alpha={a}: {json.dumps(ev, ensure_ascii=False)}")

    lines.append("\n=== (B) Couverture totale : P(tumeur entière couverte) >= 1 - delta ===")
    for dlt in DELTAS:
        r = full_cover_radius(stats["s_full"][cal], dlt)
        if not np.isfinite(r) or r > R_GRID[-1]:
            lines.append(f"delta={dlt}: marge requise = {r} > {R_GRID[-1]} mm "
                         f"(il faudrait chiffrer bien plus, voire toute l'image)")
            continue
        ri = int(np.searchsorted(R_GRID, np.ceil(r)))
        ev = evaluate(stats, test, ri)
        rows.append(dict(methode=f"Couverture totale delta={dlt}", **ev))
        lines.append(f"delta={dlt}: {json.dumps(ev, ensure_ascii=False)}")

    # --- Validité sur N_SPLITS découpages aléatoires
    lines.append(f"\n=== Validité sur {N_SPLITS} découpages aléatoires calibration/test ===")
    for a in ALPHAS:
        test_fnr, radii, tiles_pct, n_fallback = [], [], [], 0
        for _ in range(N_SPLITS):
            p = rng.permutation(n)
            c, t = p[: n // 2], p[n // 2:]
            ri = crc_radius(stats["fnr"][c], a)
            if ri is None:
                # Repli obligatoire (sinon biais de sélection) : on chiffre toute l'image.
                n_fallback += 1
                radii.append(np.inf)
                test_fnr.append(0.0)
                tiles_pct.append(100.0)
                continue
            radii.append(R_GRID[ri])
            test_fnr.append(stats["fnr"][t, ri].mean())
            tiles_pct.append(np.mean(stats["tiles"][t, ri] / stats["n_tiles_brain"][t]) * 100)
        test_fnr = np.array(test_fnr)
        lines.append(f"alpha={a}: FNR test moyen = {test_fnr.mean():.4f} (doit être <= {a}) ; "
                     f"marge médiane = {np.median(radii):.0f} mm ; "
                     f"% tuiles du cerveau chiffrées (moyenne) = {np.mean(tiles_pct):.1f} % ; "
                     f"découpages en repli (image entière) = {n_fallback}/{N_SPLITS} ; "
                     f"% découpages avec FNR test > alpha = {(test_fnr > a).mean() * 100:.1f} %")
    return lines, rows


def make_figures(stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean_fnr = stats["fnr"].mean(axis=0)
    pct_tiles = (stats["tiles"] / stats["n_tiles_brain"][:, None]).mean(axis=0) * 100
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(R_GRID, mean_fnr, "o-", ms=3, label="FNR moyen (tumeur hors zone chiffrée)")
    ax1.set_xlabel("Marge de dilatation r (mm)")
    ax1.set_ylabel("FNR moyen")
    ax1.set_yscale("log")
    ax2 = ax1.twinx()
    ax2.plot(R_GRID, pct_tiles, "s-", ms=3, color="tab:red", label="% tuiles du cerveau chiffrées")
    ax2.set_ylabel("% tuiles du cerveau chiffrées")
    fig.legend(loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "compromis_fnr_cout.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    device = get_device()
    print("Appareil :", device)

    if os.path.exists(STATS_PATH):
        print("Statistiques déjà calculées, chargement de", STATS_PATH)
        stats = dict(np.load(STATS_PATH))
    else:
        task_dir = download_msd(args.data_root)
        cases = list_cases(task_dir)
        print(f"{len(cases)} volumes trouvés")
        rng = np.random.default_rng(SEED)
        order = rng.permutation(len(cases))
        train_cases = [cases[i] for i in order[:N_TRAIN]]
        eval_cases = [cases[i] for i in order[N_TRAIN:]]

        model = make_model().to(device)
        if os.path.exists(MODEL_PATH):
            print("Modèle déjà entraîné, chargement de", MODEL_PATH)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        else:
            model = train_unet(train_cases, device, epochs=args.epochs)
        stats = collect_stats(model, eval_cases, device)

    lines, rows = run_calibration(stats)
    make_figures(stats)

    import csv
    with open(os.path.join(OUT_DIR, "resultats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "resume.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nRésultats enregistrés dans ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
