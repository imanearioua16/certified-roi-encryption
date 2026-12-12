# -*- coding: utf-8 -*-
"""
Étape 3 – Implémentation et vérification de la construction (chiffrement par tuiles)

Implémente le schéma de l'article (Setup, Protect, Verify, Access) avec des primitives
standard (HKDF-SHA-256, AES-256-GCM, Ed25519, arbre de Merkle SHA-256) et vérifie
expérimentalement ce que le théorème affirme :

  E1  Correction   : récupération exacte (bit à bit) avec toutes les clés ; avec la seule
                     clé « fond », les tuiles ROI restent illisibles.
  E2  Coût         : temps de Protect / Verify / Access, surcoût de stockage.
  E3  Clause (C0)  : un adversaire externe ne devine pas quelles tuiles sont ROI.
                     On compare 4 distingueurs :
                       (a) position seule (connue de tous : a priori anatomique)
                       (b) octets du chiffré seuls (distingueur neuronal)
                       (c) position + chiffré
                       (d) BASE : chiffrement sélectif classique (fond en clair)
                     Attendu : (b) ~ 0,5 ; (c) ~ (a) ; (d) ~ 1,0.
  E4  Clause (C1)  : ce que la clé « fond » révèle (géométrie des tuiles protégées) et
                     part de lésion exposée.
  E5  Clause (I)   : détection des falsifications (bit modifié, tuiles permutées,
                     substitution entre patients, en-tête modifié, tuile supprimée, rejeu).

Exécution (Kaggle, GPU + Internet) :
    !pip install -q monai nibabel
    !python test_chiffrement_tuiles.py --data_root /tmp/data --r_hat 4
--r_hat : marge calibrée (mm). 4 mm = marge conforme obtenue pour alpha = 2 % à l'étape 2c.
Durée estimée : ~20-30 min (plus ~35 min si les données / le modèle doivent être refaits).
Sorties : ./resultats_etape3b/
"""

import os
import glob
import json
import time
import argparse
import hashlib

import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt
import torch

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.exceptions import InvalidTag, InvalidSignature

SEED = 0
N_TRAIN = 200
TILE = 16
N_VOL_DIST_TRAIN = 40          # volumes pour entraîner les distingueurs
N_VOL_DIST_TEST = 20           # volumes (disjoints) pour les tester
TILES_PER_CLASS = 300          # tuiles échantillonnées par classe et par volume
MSD_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
OUT_DIR = "resultats_etape3b"
MODEL_PATHS = ["resultats_etape3b/unet_bon.pt", "resultats_etape2/unet2d_wt.pt", "resultats_etape2b/unet_bon.pt",
               "resultats_etape2c/unet_bon.pt", "resultats_etape3/unet_bon.pt", "unet2d_wt.pt"]
ZERO_NONCE = bytes(12)


# =============================================================================
# 1. Le schéma
# =============================================================================
def setup():
    return dict(K_roi=os.urandom(32), K_bg=os.urandom(32), sk=Ed25519PrivateKey.generate())


def kdf(K, header_bytes, t):
    info = b"tile" + header_bytes + np.asarray(t, dtype=np.int32).tobytes()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(K)


def leaf(t, c):
    return hashlib.sha256(np.asarray(t, dtype=np.int32).tobytes() + c).digest()


def merkle_root(leaves):
    level = list(leaves)
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0]


def tile_index(shape):
    Z, H, W = shape[:3]
    return [(z, i, j) for z in range(Z) for i in range(H // TILE) for j in range(W // TILE)]


def get_tile(raw, t):
    z, i, j = t
    return raw[z, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE]


def protect(keys, raw, protected, header):
    """raw : (Z, H, W, C) valeurs brutes ; protected : ensemble des tuiles ROI."""
    header = dict(header, nonce=os.urandom(16).hex())
    hb = json.dumps(header, sort_keys=True).encode()
    cts = {}
    for t in tile_index(raw.shape):
        K = keys["K_roi"] if t in protected else keys["K_bg"]
        k = kdf(K, hb, t)
        cts[t] = AESGCM(k).encrypt(ZERO_NONCE, np.ascontiguousarray(get_tile(raw, t)).tobytes(),
                                   hb + np.asarray(t, dtype=np.int32).tobytes())
    root = merkle_root(leaf(t, cts[t]) for t in sorted(cts))
    sig = keys["sk"].sign(hb + root)
    return dict(header=header, cts=cts, sig=sig, shape=raw.shape, dtype=str(raw.dtype))


def verify(pk, obj):
    hb = json.dumps(obj["header"], sort_keys=True).encode()
    if sorted(obj["cts"]) != tile_index(obj["shape"]):
        return False                                   # tuile manquante / ajoutée
    root = merkle_root(leaf(t, obj["cts"][t]) for t in sorted(obj["cts"]))
    try:
        pk.verify(obj["sig"], hb + root)
        return True
    except InvalidSignature:
        return False


def access(class_keys, pk, obj):
    """Retourne (image, masque des tuiles lues) ou None si la vérification échoue."""
    if not verify(pk, obj):
        return None
    hb = json.dumps(obj["header"], sort_keys=True).encode()
    out = np.zeros(obj["shape"], dtype=obj["dtype"])
    read = np.zeros(obj["shape"][:3], dtype=bool)
    for t, c in obj["cts"].items():
        for K in class_keys:
            try:
                pt = AESGCM(kdf(K, hb, t)).decrypt(ZERO_NONCE, c,
                                                   hb + np.asarray(t, dtype=np.int32).tobytes())
            except InvalidTag:
                continue
            z, i, j = t
            out[z, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = \
                np.frombuffer(pt, dtype=obj["dtype"]).reshape(TILE, TILE, -1)
            read[z, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = True
            break
    return out, read


class Archive:
    """Archive qui mémorise la dernière version par identifiant (protection contre le rejeu)."""
    def __init__(self):
        self.latest = {}

    def store(self, obj):
        self.latest[obj["header"]["SOPInstanceUID"]] = obj["header"]["version"]

    def accept(self, pk, obj):
        uid = obj["header"]["SOPInstanceUID"]
        return verify(pk, obj) and obj["header"]["version"] >= self.latest.get(uid, 0)


# =============================================================================
# 2. Données et segmentation (même découpage et même modèle que l'étape 2)
# =============================================================================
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
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "unet_bon.pt"))
    return model


@torch.no_grad()
def segment(model, x, device, bs=32):
    model.eval()
    out = []
    for b in range(0, x.shape[0], bs):
        xb = torch.from_numpy(x[b:b + bs]).to(device)
        out.append((torch.sigmoid(model(xb)) > 0.5).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def protected_tiles(pred, r_hat):
    """Tuiles qui touchent le masque dilaté de r_hat (règle de l'article)."""
    if not pred.any():
        return set(tile_index(pred.shape)), np.ones(pred.shape, bool)     # repli
    dil = distance_transform_edt(~pred) <= r_hat
    Z, H, W = dil.shape
    touched = dil.reshape(Z, H // TILE, TILE, W // TILE, TILE).any(axis=(2, 4))
    return {tuple(int(v) for v in t) for t in np.argwhere(touched)}, dil


# =============================================================================
# 3. Distingueurs (clause C0)
# =============================================================================
def tile_features(obj_or_tiles, ts, shape, mode):
    """mode : 'pos' (position), 'ct' (octets), 'both'."""
    Z, H, W = shape[:3]
    pos = np.array([[z / Z, i / (H // TILE), j / (W // TILE)] for z, i, j in ts], np.float32)
    if mode == "pos":
        return pos
    byts = np.stack([np.frombuffer(obj_or_tiles[t][:1024], np.uint8) for t in ts]).astype(np.float32) / 255
    if mode == "ct":
        return byts
    hist = np.stack([np.bincount(np.frombuffer(obj_or_tiles[t], np.uint8), minlength=256)
                     for t in ts]).astype(np.float32)
    hist /= hist.sum(axis=1, keepdims=True)
    return np.concatenate([pos, hist, byts[:, :64]], axis=1)


def train_mlp(Xtr, ytr, Xte, device, epochs=20):
    import torch.nn as nn
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt = torch.from_numpy(Xtr).to(device)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(device)
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        net.train()
        perm = rng.permutation(len(Xtr))
        for b in range(0, len(perm), 256):
            idx = torch.from_numpy(perm[b:b + 256]).to(device)
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(Xte).to(device)).squeeze(1)).cpu().numpy()


def auc_ci(y, s, n_boot=200):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    auc = roc_auc_score(y, s)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            boots.append(roc_auc_score(y[idx], s[idx]))
    return auc, np.percentile(boots, 2.5), np.percentile(boots, 97.5)


# =============================================================================
# 4. Programme principal
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--r_hat", type=float, default=4.0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(SEED)
    device = get_device()
    print("Appareil :", device, "| marge r_hat =", args.r_hat, "mm")

    task_dir = download_msd(args.data_root)
    cases = list_cases(task_dir)
    order = np.random.default_rng(SEED).permutation(len(cases))
    train_cases = [cases[i] for i in order[:N_TRAIN]]
    eval_cases = [cases[i] for i in order[N_TRAIN:]]

    path = next((p for p in MODEL_PATHS if os.path.exists(p)), None)
    model = make_model().to(device)
    if path:
        print("Modèle réutilisé :", path)
        model.load_state_dict(torch.load(path, map_location=device))
    else:
        print("Modèle introuvable : réentraînement (~15 min)")
        model = train_model(train_cases, device)

    keys = setup()
    pk = keys["sk"].public_key()
    lines = ["Étape 3 – implémentation et vérification de la construction",
             f"Marge r_hat = {args.r_hat} mm ; tuiles {TILE}x{TILE} ; "
             f"AES-256-GCM + HKDF-SHA-256 + Ed25519 + Merkle SHA-256"]
    rng = np.random.default_rng(SEED)
    vols = eval_cases[:N_VOL_DIST_TRAIN + N_VOL_DIST_TEST]

    perf = dict(protect=[], verify=[], access_full=[], raw_mb=[], prot_mb=[])
    correct_full, correct_bg = [], []
    dice_geom, exposure, pct_roi_tiles = [], [], []
    D = {m: {"tr": [], "te": []} for m in ["pos", "ct", "both", "selective", "selective_ct"]}
    ys = {"tr": [], "te": []}
    example = None
    first_objs = []

    for v, (ip, lp) in enumerate(vols):
        split = "tr" if v < N_VOL_DIST_TRAIN else "te"
        raw, y = load_raw(ip, lp)
        pred = segment(model, normalise(raw), device)
        P, dil = protected_tiles(pred, args.r_hat)
        header = dict(StudyInstanceUID=f"study-{os.path.basename(ip)}",
                      SeriesInstanceUID=f"series-{os.path.basename(ip)}",
                      SOPInstanceUID=f"sop-{os.path.basename(ip)}",
                      grid=[int(s) for s in raw.shape[:3]] + [TILE], r_hat=args.r_hat, version=1)

        t0 = time.time(); obj = protect(keys, raw, P, header); perf["protect"].append(time.time() - t0)
        t0 = time.time(); ok = verify(pk, obj); perf["verify"].append(time.time() - t0)
        t0 = time.time(); full = access([keys["K_bg"], keys["K_roi"]], pk, obj)
        perf["access_full"].append(time.time() - t0)
        bg_only = access([keys["K_bg"]], pk, obj)
        perf["raw_mb"].append(raw.nbytes / 1e6)
        perf["prot_mb"].append((sum(len(c) for c in obj["cts"].values()) + len(obj["sig"])
                                + len(json.dumps(obj["header"]))) / 1e6)

        # E1 : correction
        correct_full.append(ok and full is not None and np.array_equal(full[0], raw))
        roi_mask = np.zeros(raw.shape[:3], bool)
        for z, i, j in P:
            roi_mask[z, i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = True
        img_bg, read_bg = bg_only
        correct_bg.append(np.array_equal(read_bg, ~roi_mask)
                          and np.array_equal(img_bg[~roi_mask], raw[~roi_mask]))

        # E4 : ce que voit A1 (géométrie des tuiles protégées) et exposition de la lésion
        inter = (roi_mask & y).sum()
        dice_geom.append(2 * inter / max(roi_mask.sum() + y.sum(), 1))
        exposure.append((y & ~roi_mask).sum() / max(y.sum(), 1))
        pct_roi_tiles.append(len(P) / len(obj["cts"]) * 100)

        # E3 : échantillons pour les distingueurs
        all_t = tile_index(raw.shape)
        roi_t = [t for t in all_t if t in P]
        bg_t = [t for t in all_t if t not in P]
        sel = [roi_t[k] for k in rng.choice(len(roi_t), min(TILES_PER_CLASS, len(roi_t)), replace=False)] + \
              [bg_t[k] for k in rng.choice(len(bg_t), min(TILES_PER_CLASS, len(bg_t)), replace=False)]
        lab = np.array([1 if t in P else 0 for t in sel])
        ys[split].append(lab)
        for m in ["pos", "ct", "both"]:
            D[m][split].append(tile_features(obj["cts"], sel, raw.shape, m))
        # base : chiffrement sélectif classique -> les tuiles de fond sont en clair
        observed = {t: (obj["cts"][t] if t in P else np.ascontiguousarray(get_tile(raw, t)).tobytes())
                    for t in sel}
        D["selective"][split].append(tile_features(observed, sel, raw.shape, "both"))
        D["selective_ct"][split].append(tile_features(observed, sel, raw.shape, "ct"))

        if example is None and len(P) > 0:
            z = int(np.argmax(roi_mask.sum(axis=(1, 2))))
            noise = np.zeros(raw.shape[1:3], np.uint8)
            for (zz, i, j), c in obj["cts"].items():
                if zz == z:
                    noise[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE] = \
                        np.frombuffer(c[:TILE * TILE], np.uint8).reshape(TILE, TILE)
            example = dict(orig=raw[z, :, :, 0], gt=y[z], roi=roi_mask[z], a0=noise,
                           a1=img_bg[z, :, :, 0], full=full[0][z, :, :, 0])
        if len(first_objs) < 2:
            first_objs.append((raw, P, header, obj))
        if (v + 1) % 10 == 0:
            print(f"  {v + 1}/{len(vols)} volumes protégés")

    # ---------------- E1 / E2 / E4
    lines += ["\n=== E1 Correction ===",
              f"Récupération exacte avec toutes les clés : {sum(correct_full)}/{len(vols)} volumes",
              f"Clé « fond » seule : fond exact et tuiles ROI illisibles : {sum(correct_bg)}/{len(vols)} volumes",
              "\n=== E2 Coût (par volume de 155 coupes x 4 modalités) ===",
              f"Protect : {np.mean(perf['protect']):.2f} s | Verify : {np.mean(perf['verify']):.3f} s | "
              f"Access complet : {np.mean(perf['access_full']):.2f} s",
              f"Taille brute : {np.mean(perf['raw_mb']):.1f} Mo | protégée : {np.mean(perf['prot_mb']):.1f} Mo | "
              f"surcoût : {(np.mean(perf['prot_mb']) / np.mean(perf['raw_mb']) - 1) * 100:.2f} %",
              "\n=== E4 Ce que voit le détenteur de la clé « fond » (A1) ===",
              f"Tuiles protégées : {np.mean(pct_roi_tiles):.1f} % des tuiles",
              f"Dice entre tuiles protégées et lésion (géométrie révélée à A1) : médiane {np.median(dice_geom):.3f}",
              f"Lésion exposée à A1 (hors tuiles protégées) : moyenne {np.mean(exposure) * 100:.3f} % "
              f"(<= FNR, borné par alpha en espérance)"]

    # ---------------- E3 : distingueurs
    from sklearn.ensemble import HistGradientBoostingClassifier
    ytr, yte = np.concatenate(ys["tr"]), np.concatenate(ys["te"])
    lines.append(f"\n=== E3 Distingueurs (clause C0) : {len(ytr)} tuiles d'entraînement, "
                 f"{len(yte)} tuiles de test (volumes disjoints) ===")
    res = {}
    for name, m in [("(a) position seule", "pos"), ("(b) chiffré seul, distingueur neuronal", "ct"),
                    ("(c) position + chiffré", "both"), ("(d) BASE chiffrement sélectif classique", "selective"),
                    ("(e) CONTRÔLE : même distingueur neuronal, sélectif classique", "selective_ct")]:
        Xtr, Xte = np.concatenate(D[m]["tr"]), np.concatenate(D[m]["te"])
        if m in ("ct", "selective_ct"):
            s = train_mlp(Xtr - 0.5, ytr, Xte - 0.5, device)
            lines.append(f"   [{m}] écart-type des scores du réseau : {np.std(s):.4f}")
        else:
            s = HistGradientBoostingClassifier(random_state=SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        auc, lo, hi = auc_ci(yte, s)
        res[name] = (auc, lo, hi)
        lines.append(f"{name:<45} AUC = {auc:.3f}  [IC 95 % : {lo:.3f} ; {hi:.3f}]")
    gain = res["(c) position + chiffré"][0] - res["(a) position seule"][0]
    lines.append(f"Gain apporté par le chiffré au-delà de la position : {gain:+.3f} AUC (attendu ~ 0)")

    # ---------------- E5 : falsifications
    raw, P, header, obj = first_objs[0]
    raw2, P2, header2, obj2 = first_objs[1]
    archive = Archive()
    archive.store(obj)
    any_roi = next(iter(P)) if P else tile_index(raw.shape)[0]
    t_a, t_b = tile_index(raw.shape)[0], tile_index(raw.shape)[1]

    def copy(o):
        return dict(header=dict(o["header"]), cts=dict(o["cts"]), sig=o["sig"], shape=o["shape"], dtype=o["dtype"])

    tests = []
    o = copy(obj); c = bytearray(o["cts"][any_roi]); c[0] ^= 1; o["cts"][any_roi] = bytes(c)
    tests.append(("1 bit modifié dans une tuile ROI", o))
    o = copy(obj); o["cts"][t_a], o["cts"][t_b] = o["cts"][t_b], o["cts"][t_a]
    tests.append(("Deux tuiles permutées", o))
    o = copy(obj); o["cts"][t_a] = obj2["cts"][t_a]
    tests.append(("Tuile substituée depuis un autre patient", o))
    o = copy(obj); o["header"]["SOPInstanceUID"] = header2["SOPInstanceUID"]
    tests.append(("En-tête DICOM modifié (UID d'un autre patient)", o))
    o = copy(obj); del o["cts"][t_a]
    tests.append(("Tuile supprimée", o))
    o = copy(obj2); o["header"] = dict(obj["header"])
    tests.append(("Objet entier d'un autre patient sous l'en-tête du premier", o))
    lines.append("\n=== E5 Falsifications (clause I) ===")
    for name, o in tests:
        lines.append(f"{name:<55} détectée : {'OUI' if not verify(pk, o) else 'NON'}")
    old = obj
    new = protect(keys, raw, P, dict(header, version=2))
    archive.store(new)
    lines.append(f"{'Rejeu de l ancienne version (signature valide)':<55} "
                 f"signature valide : {'OUI' if verify(pk, old) else 'NON'} ; "
                 f"rejeté par l'archive : {'OUI' if not archive.accept(pk, old) else 'NON'}")

    # ---------------- figure qualitative
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 5, figsize=(14, 3.2))
    ax[0].imshow(example["orig"], cmap="gray"); ax[0].contour(example["gt"], colors="r", linewidths=0.6)
    ax[0].set_title("Original (FLAIR) and lesion", fontsize=8)
    ax[1].imshow(example["orig"], cmap="gray"); ax[1].imshow(np.ma.masked_where(~example["roi"], example["roi"]),
                                                             cmap="autumn", alpha=0.45)
    ax[1].set_title(f"Protected tiles ($r$ = {args.r_hat:g} mm)", fontsize=8)
    ax[2].imshow(example["a0"], cmap="gray"); ax[2].set_title("Outsider $\\mathcal{A}_0$ (no key)", fontsize=8)
    ax[3].imshow(example["a1"], cmap="gray")
    from matplotlib.colors import ListedColormap
    ax[3].imshow(np.ma.masked_where(~example["roi"], example["roi"]), cmap=ListedColormap(["#9a9a9a"]),
                 interpolation="nearest")
    np.savez_compressed(os.path.join(OUT_DIR, "exemple_vues.npz"), **example)
    ax[3].set_title("Partial insider $\\mathcal{A}_1$ ($K_{bg}$)", fontsize=8)
    ax[4].imshow(example["full"], cmap="gray"); ax[4].set_title("Full access (exact recovery)", fontsize=8)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure_vues.png"), dpi=170)
    fig.savefig(os.path.join(OUT_DIR, "fig_views.pdf"))
    plt.close(fig)

    with open(os.path.join(OUT_DIR, "resume.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nRésultats enregistrés dans ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
