"""Kendi cekimimizde goruntu kalitesini iyilestirme deneyi.

Uygulamanin olusturdugu bir klasoru (fotograflar + VGGT pozlari) alir, ayni veride
farkli egitim ayarlarini dener ve her 8. fotografi test icin ayirarak olcer.

Kullanim (gs ortaminda):
  python iyilestirme.py                         # en son uygulama klasoru, tum ayarlar
  python iyilestirme.py --kaynak ~/proje3d/uygulama/20261214_143000
  python iyilestirme.py --ayar D_mcmc_30k       # tek ayar
Sonuclar: ~/proje3d/iyilestirme/sonuclar.csv ve karsilastirma.png
"""
import argparse, csv, json, os, shutil, subprocess, time
from pathlib import Path

H = Path.home()
PROJE = H / "proje3d"
GS_PY = H / "miniforge3/envs/gs/bin/python"
CONDA = H / "miniforge3/bin/conda"
GSPLAT_EX = PROJE / "repos/gsplat/examples"
CIKTI = PROJE / "iyilestirme"
SONUC = CIKTI / "sonuclar.csv"
ALANLAR = ["ayar", "poz", "strateji", "adim", "pose_opt", "son_isleme", "durum",
           "psnr", "ssim", "lpips", "num_gs", "sure_sn"]

# ad: (poz kaynagi, strateji, adim, pose_opt, ek_secenekler)
AYARLAR = {
    "A_temel_15k":        ("vggt",   "default", 15000, True,  []),
    "B_30k":              ("vggt",   "default", 30000, True,  []),
    "C_30k_poseoptsuz":   ("vggt",   "default", 30000, False, []),
    "D_mcmc_30k":         ("vggt",   "mcmc",    30000, True,  []),
    "E_mcmc_30k_bilgrid": ("vggt",   "mcmc",    30000, True,  ["--post_processing", "bilateral_grid"]),
    "F_colmap_mcmc_30k":  ("colmap", "mcmc",    30000, True,  []),
}


def son_kaynak():
    adaylar = [d for d in (PROJE / "uygulama").glob("*/")
               if (d / "sparse/images.bin").exists() and len(list((d / "images").glob("*.jpg"))) >= 20]
    if not adaylar:
        raise SystemExit("Uygun uygulama klasoru bulunamadi (en az 20 fotograf + VGGT pozlari).")
    return sorted(adaylar)[-1]


def colmap_hazirla(kaynak):
    """Ayni fotograflarla COLMAP pozlari (fotograf sayisi yogun oldugu icin calismasi beklenir)."""
    d = CIKTI / "veri_colmap"
    if (d / "sparse/0/images.bin").exists():
        return d
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True)
    for f in sorted((kaynak / "images").glob("*.jpg")):
        os.symlink(f, d / "images" / f.name)
    print("  COLMAP calisiyor (islemcide, birkac dakika)...", flush=True)
    with open(d / "colmap.log", "w") as log:
        subprocess.run([str(CONDA), "run", "-n", "colmap", "colmap", "automatic_reconstructor",
                        "--workspace_path", str(d), "--image_path", str(d / "images"), "--dense", "0",
                        "--single_camera", "1", "--camera_model", "PINHOLE", "--use_gpu", "0", "--num_threads", "6"],
                       stdout=log, stderr=subprocess.STDOUT)
    if not (d / "sparse/0/images.bin").exists():
        raise RuntimeError(f"COLMAP model uretemedi, log: {d / 'colmap.log'}")
    return d


def bitmisler():
    if not SONUC.exists():
        return set()
    with open(SONUC) as f:
        return {r["ayar"] for r in csv.DictReader(f) if r["durum"] == "tamam"}


def kaydet(satir):
    satirlar = []
    if SONUC.exists():
        with open(SONUC) as f:
            satirlar = [r for r in csv.DictReader(f) if r["ayar"] != satir["ayar"]]
    satirlar.append(satir)
    with open(SONUC, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in ALANLAR} for r in satirlar)


def calistir(ad, kaynak):
    poz, strateji, adim, pose_opt, ek = AYARLAR[ad]
    veri = kaynak if poz == "vggt" else colmap_hazirla(kaynak)
    out = CIKTI / ad
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    komut = [GS_PY, "simple_trainer.py", strateji, "--data_dir", veri, "--data_factor", 1,
             "--result_dir", out, "--max_steps", adim, "--test_every", 8,
             "--eval_steps", adim, "--save_steps", adim, "--ply_steps", adim, "--save_ply",
             "--disable_viewer", "--disable_video", *(["--pose_opt"] if pose_opt else []), *ek]
    print(f"\n=== {ad}: poz={poz} strateji={strateji} adim={adim} pose_opt={pose_opt} {' '.join(ek)} ===", flush=True)
    t0 = time.time()
    with open(out / "egitim.log", "w") as log:
        kod = subprocess.run([str(c) for c in komut], stdout=log, stderr=subprocess.STDOUT, cwd=GSPLAT_EX).returncode
    satir = dict(ayar=ad, poz=poz, strateji=strateji, adim=adim, pose_opt=pose_opt,
                 son_isleme=" ".join(ek[1:]) if ek else "", sure_sn=round(time.time() - t0))
    stats = sorted((out / "stats").glob("val_step*.json"))
    if kod != 0 or not stats:
        print(f"  HATA (kod {kod}), log: {out / 'egitim.log'}")
        satir["durum"] = "hata"
    else:
        st = json.loads(stats[-1].read_text())
        satir.update(durum="tamam", psnr=round(st["psnr"], 3), ssim=round(st["ssim"], 4),
                     lpips=round(st["lpips"], 4), num_gs=st.get("num_GS", ""))
        print(f"  PSNR {st['psnr']:.2f} | SSIM {st['ssim']:.3f} | LPIPS {st['lpips']:.3f} | "
              f"{satir['num_gs']} Gaussian | {satir['sure_sn']} sn", flush=True)
    kaydet(satir)


def karsilastirma_gorseli(test_no):
    """Ayni test fotografi: gercek + her ayarin urettigi goruntu."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    sonuc = {}
    if SONUC.exists():
        with open(SONUC) as f:
            sonuc = {r["ayar"]: r for r in csv.DictReader(f) if r["durum"] == "tamam"}
    paneller = []
    for ad in AYARLAR:
        p = sorted((CIKTI / ad / "renders").glob(f"val_step*_{test_no:04d}.png"))
        if ad in sonuc and p:
            im = np.asarray(Image.open(p[-1]))
            if not paneller:
                paneller.append(("Gerçek fotoğraf", im[:, : im.shape[1] // 2]))
            r = sonuc[ad]
            paneller.append((f"{ad}\nPSNR {float(r['psnr']):.1f} | LPIPS {float(r['lpips']):.3f}",
                             im[:, im.shape[1] // 2:]))
    if not paneller:
        print("karsilastirma icin render bulunamadi"); return
    n = len(paneller); sutun = min(n, 4); satir = (n + sutun - 1) // sutun
    fig, axs = plt.subplots(satir, sutun, figsize=(4 * sutun, 3.6 * satir), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, (baslik, im) in zip(axs.flat, paneller):
        ax.imshow(im); ax.set_title(baslik, fontsize=9)
    fig.tight_layout()
    fig.savefig(CIKTI / "karsilastirma.png", dpi=170)
    print("gorsel:", CIKTI / "karsilastirma.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", type=Path, help="uygulama klasoru (varsayilan: en sonuncusu)")
    ap.add_argument("--ayar", nargs="*", default=list(AYARLAR))
    ap.add_argument("--yeniden", action="store_true")
    ap.add_argument("--test_no", type=int, default=1, help="karsilastirma gorseli icin test fotografi sirasi")
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)
    kaynak = a.kaynak.expanduser() if a.kaynak else son_kaynak()
    print("kaynak:", kaynak, "|", len(list((kaynak / "images").glob("*.jpg"))), "fotograf")
    bitmis = set() if a.yeniden else bitmisler()
    for ad in a.ayar:
        if ad in bitmis:
            print(f"{ad}: zaten bitmis, atlaniyor"); continue
        try:
            calistir(ad, kaynak)
        except Exception as e:
            print(f"  {ad} atlandi: {e}")
            kaydet(dict(ayar=ad, durum=f"hata: {e}"))
    karsilastirma_gorseli(a.test_no)


if __name__ == "__main__":
    main()
