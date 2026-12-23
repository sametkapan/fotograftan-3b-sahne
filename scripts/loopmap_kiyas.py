#!/usr/bin/env python
"""Kendi 40 fotografimizda uc poz kaynaginin karsilastirmasi: VGGT, COLMAP, LoopMap.

LoopMap pozlari baska bir ortamda (FeedForward-for-LichtFeld-Studio, Windows) uretildi;
bu betik onlari yalnizca OKUR. VGGT ve COLMAP pozlari kopyalar uzerinde sure olculerek
yeniden hesaplanir. Uc yontem de PIKSEL PIKSEL AYNI fotograflarla (uygulamanin 0000-0039.jpg
dosyalari) ve AYNI ayarla egitilir: MCMC, 15000 adim, pose_opt kapali, her 8. fotograf test
(0000, 0008, 0016, 0024, 0032), seed gsplat'te sabit (42).

Hicbir mevcut dosyanin uzerine yazmaz; her sey ~/proje3d/loopmap_karsilastirma altina gider.

Kullanim (gs ortaminda, uygulama KAPALIYKEN):
  python loopmap_kiyas.py --kontrol     # sadece eslestirme + veri klasorleri + okuma testi (egitim yok)
  python loopmap_kiyas.py               # poz sureleri + 3 egitim (~1 saat)
  python loopmap_kiyas.py --yontem loopmap   # tek yontem
"""
import argparse, csv, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

H = Path.home()
PROJE = H / "proje3d"
KAYNAK = PROJE / "uygulama/20261214_143647"          # bizim 40 fotograf + VGGT pozlari (salt okunur)
LOOPMAP = Path("/mnt/c/Users/kapan/Desktop/YapayZekaVeUzmanSistemler/FeedForward/ciktilar/3Dsungerbob")
CIKTI = PROJE / "loopmap_karsilastirma"
GS_PY = H / "miniforge3/envs/gs/bin/python"
VGGT_PY = H / "miniforge3/envs/vggt/bin/python"
CONDA = H / "miniforge3/bin/conda"
VGGT_DIR = PROJE / "repos/vggt"
GSPLAT_EX = PROJE / "repos/gsplat/examples"
ADIM = 15000
STRATEJI = "mcmc"
YONTEMLER = ["vggt", "colmap", "loopmap"]
ALANLAR = ["yontem", "poz_sure_sn", "poz_bulunan_kare", "baslangic_nokta", "egitim_sure_sn",
           "num_gs", "psnr", "ssim", "lpips", "not"]


def bizim_fotograflar():
    return sorted((KAYNAK / "images").glob("*.jpg"))


# ------------------------------------------------------------ 1) LoopMap kare eslemesi
def kucuk(yol):
    return np.asarray(Image.open(yol).convert("L").resize((96, 128), Image.BILINEAR), dtype=np.float32)


def loopmap_eslestir():
    """frame_XXXXXX.jpg -> 0000.jpg eslemesini goruntu icerigine bakarak kurar ve dogrular."""
    meta = json.loads((LOOPMAP / "feedforward.json").read_text(encoding="utf-8"))
    kareler = [f["image"] for f in meta["frames"]]
    bizim = bizim_fotograflar()
    assert len(kareler) == len(bizim) == 40, f"kare sayisi uyusmuyor: LoopMap {len(kareler)}, bizim {len(bizim)}"
    for yol in bizim[:1] + [LOOPMAP / "images" / kareler[0]]:
        assert Image.open(yol).size == (768, 1024), f"{yol} boyutu {Image.open(yol).size}, 768x1024 bekleniyordu"
    A = np.stack([kucuk(LOOPMAP / "images" / k) for k in kareler])
    B = np.stack([kucuk(p) for p in bizim])
    fark = np.abs(A[:, None] - B[None]).mean(axis=(2, 3))         # 40 x 40 ortalama mutlak fark
    esleme, rapor, sorun = {}, [], False
    for i, k in enumerate(kareler):
        sira = np.argsort(fark[i])
        en_iyi, ikinci = fark[i, sira[0]], fark[i, sira[1]]
        esleme[k] = bizim[sira[0]].name
        rapor.append((k, bizim[sira[0]].name, en_iyi, ikinci))
        if en_iyi > 0.25 * ikinci:
            sorun = True
    if len(set(esleme.values())) != 40:
        sorun = True
    print("  LoopMap karesi -> bizim dosya | fark (0-255) | en yakin ikinci aday")
    for k, b, e, s in rapor:
        print(f"  {k} -> {b} | {e:5.2f} | {s:5.2f}")
    sirali = all(esleme[k] == bizim[i].name for i, k in enumerate(kareler))
    print(f"  esleme bire bir: {len(set(esleme.values())) == 40} | sira ayni (frame_k -> k-1): {sirali}")
    if sorun:
        raise SystemExit("ESLEME GUVENILIR DEGIL: tabloya bak, Claude'a gonder. Egitim yapilmadi.")
    return esleme


# ------------------------------------------------------------ 2) veri klasorleri
def resimleri_bagla(hedef):
    (hedef / "images").mkdir(parents=True)
    for f in bizim_fotograflar():
        os.symlink(f, hedef / "images" / f.name)


def veri_loopmap(esleme):
    d = CIKTI / "veri_loopmap"
    if d.exists():
        return d
    resimleri_bagla(d)
    sp = d / "sparse/0"; sp.mkdir(parents=True)
    shutil.copy(LOOPMAP / "sparse/0/cameras.txt", sp / "cameras.txt")
    shutil.copy(LOOPMAP / "sparse/0/points3D.txt", sp / "points3D.txt")
    satirlar, degisen = [], 0
    for s in (LOOPMAP / "sparse/0/images.txt").read_text(encoding="utf-8").splitlines():
        p = s.split()
        if s and not s.startswith("#") and len(p) >= 10 and p[-1] in esleme:   # goruntu satiri
            p[-1] = esleme[p[-1]]; s = " ".join(p); degisen += 1
        satirlar.append(s)
    assert degisen == 40, f"images.txt'de 40 goruntu satiri bekleniyordu, {degisen} bulundu"
    (sp / "images.txt").write_text("\n".join(satirlar) + "\n")
    return d


def poz_vggt(olc):
    """VGGT'yi uygulamadaki ayarla (conf 2.0, bizim demo_colmap degisiklikleriyle) kopya uzerinde calistirir."""
    d = CIKTI / "veri_vggt"
    if (d / "sparse/images.bin").exists():
        return d, json.loads((d / "sure.json").read_text())["sn"] if (d / "sure.json").exists() else None
    if not olc:
        return None, None
    shutil.rmtree(d, ignore_errors=True)
    (d / "images").mkdir(parents=True)
    for f in bizim_fotograflar():
        shutil.copy(f, d / "images" / f.name)          # demo_colmap images klasorunu okur; kopya guvenli
    print("  VGGT calisiyor...", flush=True)
    t0 = time.time()
    with open(d / "vggt.log", "w") as log:
        p = subprocess.run([str(VGGT_PY), "demo_colmap.py", "--scene_dir", str(d), "--conf_thres_value", "2.0"],
                           cwd=VGGT_DIR, stdout=log, stderr=subprocess.STDOUT)
    sn = time.time() - t0
    if p.returncode != 0 or not (d / "sparse/images.bin").exists():
        raise SystemExit(f"VGGT basarisiz, bkz. {d / 'vggt.log'}")
    (d / "sure.json").write_text(json.dumps({"sn": sn}))
    return d, sn


def poz_colmap(olc):
    """COLMAP'i iyilestirme.py'deki ayarla (tek kamera, PINHOLE, CPU, 6 is parcacigi) kopya uzerinde calistirir."""
    d = CIKTI / "veri_colmap"
    if (d / "sparse/0/images.bin").exists():
        return d, json.loads((d / "sure.json").read_text())["sn"] if (d / "sure.json").exists() else None
    if not olc:
        return None, None
    shutil.rmtree(d, ignore_errors=True)
    resimleri_bagla(d)
    print("  COLMAP calisiyor (islemcide, ~10 dk)...", flush=True)
    t0 = time.time()
    with open(d / "colmap.log", "w") as log:
        subprocess.run([str(CONDA), "run", "-n", "colmap", "colmap", "automatic_reconstructor",
                        "--workspace_path", str(d), "--image_path", str(d / "images"), "--dense", "0",
                        "--single_camera", "1", "--camera_model", "PINHOLE", "--use_gpu", "0", "--num_threads", "6"],
                       stdout=log, stderr=subprocess.STDOUT)
    sn = time.time() - t0
    if not (d / "sparse/0/images.bin").exists():
        raise SystemExit(f"COLMAP basarisiz, bkz. {d / 'colmap.log'}")
    (d / "sure.json").write_text(json.dumps({"sn": sn}))
    return d, sn


# ------------------------------------------------------------ 3) okuma testi ve sayimlar
def model_klasoru(veri):
    return veri / "sparse/0" if (veri / "sparse/0").exists() else veri / "sparse"


def sayimlar(veri):
    import pycolmap
    rec = pycolmap.Reconstruction(str(model_klasoru(veri)))
    return len(rec.images), len(rec.points3D)


def gsplat_okuma_testi(veri):
    """gsplat'in kendi okuyucusu bu klasoru okuyabiliyor mu, test kareleri hangileri?"""
    sys.path.insert(0, str(GSPLAT_EX))
    from datasets.colmap import Parser, Dataset
    p = Parser(data_dir=str(veri), factor=1, normalize=True, test_every=8)
    test = Dataset(p, split="val")
    adlar = [p.image_names[i] for i in test.indices]
    return len(p.image_names), adlar, p.points.shape[0]


# ------------------------------------------------------------ 4) egitim
def egit(yontem, veri):
    out = CIKTI / f"egitim_{yontem}"
    if (out / "stats").exists() and list((out / "stats").glob("val_step*.json")):
        print(f"  {yontem}: egitim zaten var, atlaniyor ({out})")
    else:
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        komut = [str(GS_PY), "simple_trainer.py", STRATEJI, "--data_dir", str(veri), "--data_factor", "1",
                 "--result_dir", str(out), "--max_steps", str(ADIM), "--test_every", "8",
                 "--eval_steps", str(ADIM), "--save_steps", str(ADIM), "--ply_steps", str(ADIM), "--save_ply",
                 "--disable_viewer", "--disable_video"]
        (out / "komut.txt").write_text(" ".join(komut) + "\n")
        print(f"  {yontem}: egitim basladi ({ADIM} adim)...", flush=True)
        t0 = time.time()
        with open(out / "egitim.log", "w") as log:
            p = subprocess.run(komut, cwd=GSPLAT_EX, stdout=log, stderr=subprocess.STDOUT)
        (out / "sure.json").write_text(json.dumps({"sn": time.time() - t0}))
        if p.returncode != 0:
            raise SystemExit(f"{yontem} egitimi basarisiz, bkz. {out / 'egitim.log'}")
    st = json.loads(sorted((out / "stats").glob("val_step*.json"))[-1].read_text())
    sure = json.loads((out / "sure.json").read_text())["sn"] if (out / "sure.json").exists() else None
    ply = sorted((out / "ply").glob("*.ply"))[-1]
    hedef = CIKTI / "ply" / f"{yontem}_{STRATEJI}_{ADIM}adim.ply"
    hedef.parent.mkdir(exist_ok=True)
    if not hedef.exists():
        os.link(ply, hedef)
    return st, sure, hedef


# ------------------------------------------------------------ ana akis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kontrol", action="store_true", help="egitim ve poz hesabi yapmadan kontrol")
    ap.add_argument("--yontem", nargs="*", default=YONTEMLER, choices=YONTEMLER)
    a = ap.parse_args()
    CIKTI.mkdir(parents=True, exist_ok=True)

    print("== 1) LoopMap karelerini bizim fotograflarla eslestirme")
    esleme = loopmap_eslestir()

    print("== 2) Veri klasorleri")
    veriler, poz_sure = {}, {}
    if "loopmap" in a.yontem:
        veriler["loopmap"] = veri_loopmap(esleme)
        meta = json.loads((LOOPMAP / "feedforward.json").read_text(encoding="utf-8"))
        poz_sure["loopmap"] = meta.get("duration_seconds")
    if "vggt" in a.yontem:
        veriler["vggt"], poz_sure["vggt"] = poz_vggt(olc=not a.kontrol)
    if "colmap" in a.yontem:
        veriler["colmap"], poz_sure["colmap"] = poz_colmap(olc=not a.kontrol)

    print("== 3) Okuma testi (gsplat'in kendi okuyucusuyla)")
    for y, v in veriler.items():
        if v is None:
            print(f"  {y}: pozlar henuz hesaplanmadi (kontrol modunda hesaplanmaz)"); continue
        n, test, nokta = gsplat_okuma_testi(v)
        print(f"  {y}: {n} fotograf okundu, baslangic noktasi {nokta}, test kareleri {test}")
        assert test == ["0000.jpg", "0008.jpg", "0016.jpg", "0024.jpg", "0032.jpg"], "test kareleri beklenenden farkli"

    if a.kontrol:
        print("== Kontrol bitti. Egitim yapilmadi. Ciktiyi Claude'a gonder.")
        return

    print("== 4) Egitimler")
    satirlar = []
    for y in a.yontem:
        st, sure, ply = egit(y, veriler[y])
        kare, nokta = sayimlar(veriler[y])
        satirlar.append({"yontem": y, "poz_sure_sn": f"{poz_sure[y]:.1f}" if poz_sure[y] else "",
                         "poz_bulunan_kare": f"{kare}/40", "baslangic_nokta": nokta,
                         "egitim_sure_sn": f"{sure:.0f}" if sure else "", "num_gs": st.get("num_GS", ""),
                         "psnr": f"{st['psnr']:.2f}", "ssim": f"{st['ssim']:.3f}", "lpips": f"{st['lpips']:.3f}",
                         "not": {"loopmap": "Windows'ta, baska ortamda olculdu (model yukleme dahil)",
                                 "vggt": "WSL, GPU (model yukleme dahil)",
                                 "colmap": "WSL, CPU 6 is parcacigi"}[y]})
        print(f"  {y}: PSNR {st['psnr']:.2f}  SSIM {st['ssim']:.3f}  LPIPS {st['lpips']:.3f}  -> {ply}")

    with open(CIKTI / "sonuclar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR); w.writeheader(); w.writerows(satirlar)
    print("\nYontem | Poz suresi (sn) | Poz bulunan kare | Baslangic noktasi | Egitim suresi (sn) | Gaussian | PSNR | SSIM | LPIPS")
    for r in satirlar:
        print(" | ".join(str(r[k]) for k in ALANLAR[:-1]))
    print(f"\nSonuclar: {CIKTI / 'sonuclar.csv'}  |  ply dosyalari: {CIKTI / 'ply'}")


if __name__ == "__main__":
    main()
