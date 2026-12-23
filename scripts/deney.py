#!/usr/bin/env python
"""Az sayida fotograftan 3D rekonstruksiyon deneyi (bonsai).

Her fotograf sayisi N icin uc yontemle kamera pozu bulunur:
  oracle : veri setinin 292 fotograftan hesaplanmis pozlari (ust sinir)
  colmap : klasik SfM, sadece N egitim fotografi ile
  vggt   : VGGT transformer, tek ileri gecis, sadece N egitim fotografi ile
  vggt_ba: VGGT + bundle adjustment (demo_colmap --use_ba)
Ardindan ayni 3DGS egitimi (gsplat) yapilir ve SABIT bir test kumesinde olculur.

Test protokolu: test fotograflari poz tahminine hic girmez. Yontemin egitim
kameralari oracle'a benzerlik donusumuyle (Umeyama) hizalanir; test kameralari
oracle pozlariyla, yontemin kendi odak uzakligiyla olusturulur.

Kullanim (gs ortaminda):
  python deney.py                      # tum deney
  python deney.py --N 24 --yontem vggt # tek bir kosu
Sonuclar ~/proje3d/deney/sonuclar.csv dosyasina eklenir; biten kosular atlanir.
"""
import argparse, csv, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

H = Path.home()
PROJE = H / "proje3d"
BONSAI = PROJE / "data/mipnerf360/bonsai"
IMG = BONSAI / "images_4"
ORACLE_YOL = BONSAI / "sparse/0"
DENEY = PROJE / "deney"
CONDA = H / "miniforge3/bin/conda"
VGGT_DIR = PROJE / "repos/vggt"
GSPLAT_EX = PROJE / "repos/gsplat/examples"
SONUC = DENEY / "sonuclar.csv"
COLMAP_GPU = False  # --colmap_gpu ile acilir
# COLMAP_BIN ortam degiskeni verilirse o program kullanilir (orn. /usr/bin/colmap), yoksa conda'daki
COLMAP_KOMUT = [os.environ["COLMAP_BIN"]] if os.environ.get("COLMAP_BIN") else [CONDA, "run", "-n", "colmap", "colmap"]
ALANLAR = ["N", "yontem", "durum", "kayitli", "poz_sure_sn", "aci_medyan", "aci_maks",
           "konum_medyan_yuzde", "odak_orani", "odak_orani_oracle", "psnr", "ssim", "lpips",
           "num_gs", "egitim_sure_sn"]


# ---------------------------------------------------------------- yardimcilar
def oku(yol):
    """COLMAP modelini oku -> (rec, {ad: kamera bilgisi}) ; sadece kayitli goruntuler."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(yol))
    kam = {}
    for iid in rec.reg_image_ids():
        img = rec.images[iid]
        T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        R = np.asarray(T.rotation.matrix()); t = np.asarray(T.translation)
        cam = rec.cameras[img.camera_id]
        kam[img.name] = dict(R_c2w=R.T, C=-R.T @ t, K=np.asarray(cam.calibration_matrix()),
                             w=cam.width, h=cam.height, id=iid)
    return rec, kam


def noktalar(rec, izinli=None):
    """3D noktalar ve renkleri; izinli verilirse sadece o goruntulerde gorulenler."""
    xyz, rgb = [], []
    for p in rec.points3D.values():
        if izinli is not None and not any(el.image_id in izinli for el in p.track.elements):
            continue
        xyz.append(np.asarray(p.xyz)); rgb.append(np.asarray(p.color))
    return np.array(xyz).reshape(-1, 3), np.array(rgb).reshape(-1, 3)


def umeyama(X, Y):
    """Y ~ s*R*X + t olacak sekilde benzerlik donusumu (yansima yok)."""
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / Xc.var(0).sum()
    return s, R, my - s * R @ mx


def aci_farki(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def olcekle(k, W, Hh):
    """Kamera matrisini W x Hh cozunurluge olcekle."""
    K = k["K"].copy()
    K[0] *= W / k["w"]; K[1] *= Hh / k["h"]
    return K


def secim(N):
    """Sabit test kumesi (her 8. fotograf) ve havuzdan esit aralikli N egitim fotografi."""
    adlar = sorted(os.listdir(IMG))
    test = adlar[::8]
    havuz = [a for i, a in enumerate(adlar) if i % 8 != 0]
    idx = np.unique(np.linspace(0, len(havuz) - 1, N).round().astype(int))
    return [havuz[i] for i in idx], test


def calistir(komut, log, cwd=None):
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in komut], stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
    return r.returncode, time.time() - t0


# ---------------------------------------------------------------- poz tahmini
def poz_tahmini(yontem, egitim, d, oracle, yeniden=False):
    """-> (rec, kam, sure) ; basarisizsa rec None."""
    if yontem == "oracle":
        rec, kam = oracle
        return rec, {a: kam[a] for a in egitim if a in kam}, 0.0

    bitti = d / "poz_tamam.json"
    if yeniden or not bitti.exists():
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True)
        for a in egitim:
            shutil.copy(IMG / a, d / "images" / a)
        if yontem == "colmap":
            kod, sure = calistir([*COLMAP_KOMUT, "automatic_reconstructor",
                                  "--workspace_path", d, "--image_path", d / "images", "--dense", "0",
                                  "--single_camera", "1", "--camera_model", "PINHOLE",
                                  "--use_gpu", "1" if COLMAP_GPU else "0"], d / "poz.log")
        else:
            ek = ["--use_ba"] if yontem == "vggt_ba" else []
            kod, sure = calistir([CONDA, "run", "-n", "vggt", "python", "demo_colmap.py",
                                  "--scene_dir", d, "--conf_thres_value", "2.0", *ek], d / "poz.log", cwd=VGGT_DIR)
        bitti.write_text(json.dumps({"kod": kod, "sure": sure}))
    sure = json.loads(bitti.read_text())["sure"]

    # COLMAP birden fazla model uretebilir: en cok kayitli goruntusu olani sec
    adaylar = [p for p in (d / "sparse").glob("*") if p.is_dir()] if yontem == "colmap" else [d / "sparse"]
    en_iyi = None
    for yol in adaylar:
        if not (yol / "images.bin").exists() and not (yol / "images.txt").exists():
            continue
        try:
            rec, kam = oku(yol)
        except Exception as e:  # bozuk model
            print("  model okunamadi:", yol, e)
            continue
        if en_iyi is None or len(kam) > len(en_iyi[1]):
            en_iyi = (rec, kam)
    if en_iyi is None:
        return None, {}, sure
    return en_iyi[0], en_iyi[1], sure


# ---------------------------------------------------------------- sahne yazimi
def sahne_yaz(yontem, rec, kam, egitim, test, oracle, hedef):
    """Hizalanmis egitim kameralari + oracle test kameralari ile COLMAP TXT modeli yazar."""
    o_rec, o_kam = oracle
    W, Hh = Image.open(IMG / test[0]).size
    kayitli = [a for a in egitim if a in kam]

    X = np.array([kam[a]["C"] for a in kayitli]); Y = np.array([o_kam[a]["C"] for a in kayitli])
    s, R, t = umeyama(X, Y)
    yaricap = np.linalg.norm(Y - Y.mean(0), axis=1).mean()
    konum = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1) / yaricap * 100
    aci = np.array([aci_farki(o_kam[a]["R_c2w"], R @ kam[a]["R_c2w"]) for a in kayitli])

    Ks = {a: olcekle(kam[a], W, Hh) for a in kayitli}
    fx = float(np.median([Ks[a][0, 0] / W for a in kayitli]))
    fy = float(np.median([Ks[a][1, 1] / Hh for a in kayitli]))
    fx_o = float(np.median([olcekle(o_kam[a], W, Hh)[0, 0] / W for a in kayitli]))
    K_test = np.array([[fx * W, 0, W / 2], [0, fy * Hh, Hh / 2], [0, 0, 1]])

    if hedef.exists():
        shutil.rmtree(hedef)
    (hedef / "images").mkdir(parents=True); (hedef / "sparse/0").mkdir(parents=True)
    kameralar, goruntuler = [], []
    for i, a in enumerate(sorted(kayitli + test), start=1):
        os.symlink(IMG / a, hedef / "images" / a)
        if a in kayitli:
            Rc2w = R @ kam[a]["R_c2w"]; C = s * R @ kam[a]["C"] + t; K = Ks[a]
        else:
            Rc2w = o_kam[a]["R_c2w"]; C = o_kam[a]["C"]; K = K_test
        Rw2c = Rc2w.T; tv = -Rw2c @ C
        qx, qy, qz, qw = Rotation.from_matrix(Rw2c).as_quat()
        kameralar.append(f"{i} PINHOLE {W} {Hh} {K[0,0]:.6f} {K[1,1]:.6f} {K[0,2]:.6f} {K[1,2]:.6f}")
        goruntuler.append(f"{i} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} "
                          f"{tv[0]:.12f} {tv[1]:.12f} {tv[2]:.12f} {i} {a}\n")

    if yontem == "oracle":
        xyz, rgb = noktalar(o_rec, izinli={o_kam[a]["id"] for a in kayitli})
    else:
        xyz, rgb = noktalar(rec)
        xyz = (s * (R @ xyz.T)).T + t
    nokta_satir = [f"{j} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])} 0"
                   for j, (p, c) in enumerate(zip(xyz, rgb), start=1)]

    sp = hedef / "sparse/0"
    (sp / "cameras.txt").write_text("\n".join(kameralar) + "\n")
    (sp / "images.txt").write_text("\n".join(goruntuler) + "\n")
    (sp / "points3D.txt").write_text("\n".join(nokta_satir) + "\n")
    (hedef / "test_list.txt").write_text("\n".join(test) + "\n")
    return dict(kayitli=len(kayitli), aci_medyan=float(np.median(aci)), aci_maks=float(aci.max()),
                konum_medyan_yuzde=float(np.median(konum)), odak_orani=fx, odak_orani_oracle=fx_o,
                nokta=len(xyz))


# ---------------------------------------------------------------- ana akis
def bitmis_kosular():
    if not SONUC.exists():
        return set()
    with open(SONUC) as f:
        return {(int(r["N"]), r["yontem"]) for r in csv.DictReader(f)}


def kaydet(satir):
    """Ayni (N, yontem) icin eski satir varsa onu yenisiyle degistirir."""
    satirlar = []
    if SONUC.exists():
        with open(SONUC) as f:
            satirlar = [r for r in csv.DictReader(f)
                        if (int(r["N"]), r["yontem"]) != (int(satir["N"]), satir["yontem"])]
    satirlar.append({k: satir.get(k, "") for k in ALANLAR})
    with open(SONUC, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in ALANLAR} for r in satirlar)


def kos(N, yontem, oracle, adim, sadece_sahne=False, yeniden=False):
    egitim, test = secim(N)
    print(f"\n=== N={N} yontem={yontem} ({len(egitim)} egitim, {len(test)} test) ===", flush=True)
    rec, kam, poz_sure = poz_tahmini(yontem, egitim, DENEY / "poz" / f"N{N}_{yontem}", oracle, yeniden)
    satir = dict(N=N, yontem=yontem, poz_sure_sn=round(poz_sure, 1), kayitli=len(kam))
    if rec is None or len(kam) < 3:
        print(f"  poz tahmini basarisiz (kayitli: {len(kam)})")
        satir["durum"] = "poz_basarisiz"
        return satir
    sahne = DENEY / "sahne" / f"N{N}_{yontem}"
    bilgi = sahne_yaz(yontem, rec, kam, egitim, test, oracle, sahne)
    satir.update({k: v for k, v in bilgi.items() if k in ALANLAR})
    print(f"  kayitli {bilgi['kayitli']}/{len(egitim)} | aci medyan {bilgi['aci_medyan']:.2f} derece"
          f" | konum medyan %{bilgi['konum_medyan_yuzde']:.2f} | nokta {bilgi['nokta']}", flush=True)
    if sadece_sahne:
        satir["durum"] = "sadece_sahne"
        return satir

    cikti = DENEY / "egitim" / f"N{N}_{yontem}"
    if cikti.exists():
        shutil.rmtree(cikti)
    cikti.mkdir(parents=True)
    kod, sure = calistir([sys.executable, "simple_trainer.py", "default", "--data_dir", sahne,
                          "--data_factor", "1", "--result_dir", cikti, "--max_steps", adim,
                          "--disable_viewer"], cikti / "egitim.log", cwd=GSPLAT_EX)
    satir["egitim_sure_sn"] = round(sure, 1)
    stats = sorted((cikti / "stats").glob("val_step*.json"))
    if kod != 0 or not stats:
        print(f"  egitim hatasi (kod {kod}), log: {cikti / 'egitim.log'}")
        satir["durum"] = "egitim_hatasi"
        return satir
    st = json.loads(stats[-1].read_text())
    satir.update(durum="tamam", psnr=round(st["psnr"], 3), ssim=round(st["ssim"], 4),
                 lpips=round(st["lpips"], 4), num_gs=st.get("num_GS", ""))
    print(f"  PSNR {st['psnr']:.2f} | SSIM {st['ssim']:.3f} | LPIPS {st['lpips']:.3f}", flush=True)
    return satir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="*", default=[3, 6, 12, 24, 48])
    ap.add_argument("--yontem", nargs="*", default=["oracle", "vggt", "colmap"])
    ap.add_argument("--adim", type=int, default=7000)
    ap.add_argument("--sadece_sahne", action="store_true", help="egitim yapmadan sahneyi yaz (test icin)")
    ap.add_argument("--yeniden", action="store_true", help="biten kosulari poz tahmini dahil bastan tekrarla")
    ap.add_argument("--colmap_gpu", action="store_true", help="COLMAP'te GPU kullan (varsayilan: CPU)")
    a = ap.parse_args()
    global COLMAP_GPU
    COLMAP_GPU = a.colmap_gpu

    DENEY.mkdir(parents=True, exist_ok=True)
    oracle = oku(ORACLE_YOL)
    print(f"oracle: {len(oracle[1])} kamera | COLMAP: {' '.join(map(str, COLMAP_KOMUT))}")
    bitmis = set() if a.yeniden else bitmis_kosular()
    for N in a.N:
        for y in a.yontem:
            if (N, y) in bitmis and not a.sadece_sahne:
                print(f"N={N} {y}: zaten bitmis, atlaniyor")
                continue
            satir = kos(N, y, oracle, a.adim, a.sadece_sahne, a.yeniden)
            if not a.sadece_sahne:
                kaydet(satir)


if __name__ == "__main__":
    main()
