"""Overfitting analizi: default ve MCMC stratejileri, farkli adimlarda egitim ve test basarisi.

Ayni veride iki strateji 30000 adim egitilir. 1000, 3000, 7000, 15000 ve 30000. adimlarda:
  - test fotograflarinda (her 8. fotograf, egitime girmez) PSNR/SSIM/LPIPS,
  - egitim fotograflarinda ayni olculer (kayitli model yeniden yuklenip olculur),
  - Gaussian sayisi ve .ply dosyasi kaydedilir.
Egitim basarisi artarken test basarisi dusuyorsa overfitting vardir.

Kullanim (gs ortaminda, ~/proje3d/scripts icinde):
  python overfit.py                 # COLMAP pozlari (40 fotograf, en iyi pozlar)
  python overfit.py --poz vggt      # ayni fotograflar, VGGT pozlari
Ciktilar: ~/proje3d/overfit/<poz>/  (sonuclar.csv, overfit.png, ply/<strateji>_<adim>adim.ply)
"""
import argparse, csv, json, os, shutil, subprocess, time
from pathlib import Path

H = Path.home()
PROJE = H / "proje3d"
GS_PY = H / "miniforge3/envs/gs/bin/python"
GSPLAT_EX = PROJE / "repos/gsplat/examples"
COLMAP_VERI = PROJE / "iyilestirme/veri_colmap"
ADIMLAR = [1000, 3000, 7000, 15000, 30000]
STRATEJILER = ["default", "mcmc"]
RENK = {"default": "#257de0", "mcmc": "#f47230"}
ALANLAR = ["strateji", "adim", "test_psnr", "test_ssim", "test_lpips",
           "egitim_psnr", "egitim_ssim", "egitim_lpips", "fark_psnr", "num_gs"]


def kaynak_klasorler(poz):
    """(egitim verisi klasoru, fotograf klasoru) dondurur."""
    ilk = sorted((COLMAP_VERI / "images").iterdir())[0]
    uyg = Path(os.path.realpath(ilk)).parent.parent          # uygulama klasoru (VGGT pozlari)
    return (COLMAP_VERI if poz == "colmap" else uyg), uyg / "images"


def egitim_olcum_verisi(veri, cikti):
    """Ayni fotograflar ve pozlar; ama 'test' listesi = egitim fotograflari."""
    d = cikti / "veri_egitimde_olc"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    os.symlink(os.path.realpath(veri / "images"), d / "images")
    os.symlink(os.path.realpath(veri / "sparse"), d / "sparse")
    adlar = sorted(os.listdir(veri / "images"))
    egitim = [a for i, a in enumerate(adlar) if i % 8 != 0]   # gsplat'in test_every=8 bolunmesinin tersi
    (d / "test_list.txt").write_text("\n".join(egitim) + "\n")
    return d, len(egitim), len(adlar) - len(egitim)


def calistir(komut, log):
    with open(log, "w") as f:
        return subprocess.run([str(c) for c in komut], stdout=f, stderr=subprocess.STDOUT, cwd=GSPLAT_EX).returncode


def bul(klasor, desen):
    d = sorted(klasor.glob(desen))
    return d[-1] if d else None


def egit(strateji, veri, cikti):
    out = cikti / strateji
    son = out / "stats" / f"val_step{ADIMLAR[-1] - 1:04d}.json"
    if son.exists():
        print(f"{strateji}: egitim zaten bitmis, atlaniyor"); return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print(f"\n=== {strateji}: {ADIMLAR[-1]} adim egitim (ara olcumler: {ADIMLAR}) ===", flush=True)
    t0 = time.time()
    kod = calistir([GS_PY, "simple_trainer.py", strateji, "--data_dir", veri, "--data_factor", 1,
                    "--result_dir", out, "--max_steps", ADIMLAR[-1],
                    "--eval_steps", *ADIMLAR, "--save_steps", *ADIMLAR, "--ply_steps", *ADIMLAR,
                    "--save_ply", "--disable_viewer", "--disable_video"], out / "egitim.log")
    if kod != 0 or not son.exists():
        raise RuntimeError(f"{strateji} egitimi basarisiz, log: {out / 'egitim.log'}")
    print(f"  bitti ({(time.time() - t0) / 60:.1f} dk)", flush=True)
    return out


def egitimde_olc(strateji, out, veri_egitim, cikti):
    """Kayitli modeli yukleyip egitim fotograflarinda olcer."""
    sonuc = {}
    for a in ADIMLAR:
        hedef = cikti / f"{strateji}_egitimde_olc_{a}"
        st = bul(hedef / "stats", "val_step*.json")
        if st is None:
            ckpt = bul(out / "ckpts", f"ckpt_{a - 1}_rank*.pt")
            if ckpt is None:
                print(f"  {strateji} {a}: checkpoint yok, atlandi"); continue
            if hedef.exists():
                shutil.rmtree(hedef)
            hedef.mkdir(parents=True)
            calistir([GS_PY, "simple_trainer.py", strateji, "--data_dir", veri_egitim, "--data_factor", 1,
                      "--result_dir", hedef, "--ckpt", ckpt, "--disable_viewer", "--disable_video"],
                     hedef / "olcum.log")
            st = bul(hedef / "stats", "val_step*.json")
        if st is not None:
            sonuc[a] = json.loads(st.read_text())
    return sonuc


def egitim_kaybi(out):
    """TensorBoard kaydindan egitim kaybi (yoksa bos)."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(out / "tb")); ea.Reload()
        olay = ea.Scalars("train/loss")
        return [o.step for o in olay], [o.value for o in olay]
    except Exception as e:
        print("  egitim kaybi okunamadi:", e)
        return [], []


def ciz(satirlar, kayiplar, cikti):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paneller = 3 if any(k[0] for k in kayiplar.values()) else 2
    fig, axs = plt.subplots(1, paneller, figsize=(5.2 * paneller, 4.2))
    i = 0
    if paneller == 3:
        ax = axs[0]; i = 1
        for s, (x, y) in kayiplar.items():
            if x:
                import numpy as np
                k = 20; yy = np.convolve(y, np.ones(k) / k, mode="valid") if len(y) > k else y
                ax.plot(x[len(x) - len(yy):], yy, color=RENK[s], lw=1.8, label=s)
        ax.set_title("Eğitim kaybı (her adımda bir fotoğraf)", loc="left", fontsize=10.5)
        ax.set_xlabel("Adım"); ax.set_ylabel("Kayıp (L1 + SSIM)"); ax.set_yscale("log")
    ax = axs[i]
    for s in STRATEJILER:
        r = [x for x in satirlar if x["strateji"] == s]
        xs = [x["adim"] for x in r]
        ax.plot(xs, [x["egitim_psnr"] for x in r], color=RENK[s], lw=1.8, ls="--", marker="o", ms=5, label=f"{s}: eğitim fotoğrafları")
        ax.plot(xs, [x["test_psnr"] for x in r], color=RENK[s], lw=2.2, marker="o", ms=6, label=f"{s}: test fotoğrafları")
    ax.set_xscale("log"); ax.set_xticks(ADIMLAR); ax.set_xticklabels([f"{a // 1000}k" for a in ADIMLAR]); ax.minorticks_off()
    ax.set_title("PSNR: eğitim ve test arasındaki açıklık = overfitting", loc="left", fontsize=10.5)
    ax.set_xlabel("Adım"); ax.set_ylabel("PSNR (dB)"); ax.legend(fontsize=8, frameon=False)
    ax = axs[i + 1]
    for s in STRATEJILER:
        r = [x for x in satirlar if x["strateji"] == s]
        ax.plot([x["adim"] for x in r], [x["num_gs"] / 1e6 for x in r], color=RENK[s], lw=2.2, marker="o", ms=6, label=s)
    ax.set_xscale("log"); ax.set_xticks(ADIMLAR); ax.set_xticklabels([f"{a // 1000}k" for a in ADIMLAR]); ax.minorticks_off()
    ax.set_title("Gaussian sayısı", loc="left", fontsize=10.5)
    ax.set_xlabel("Adım"); ax.set_ylabel("Milyon"); ax.legend(fontsize=8, frameon=False)
    for a in axs:
        a.grid(alpha=0.25); [a.spines[k].set_visible(False) for k in ("top", "right")]
    fig.tight_layout(); fig.savefig(cikti / "overfit.png", dpi=170); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poz", choices=["colmap", "vggt"], default="colmap")
    a = ap.parse_args()
    veri, foto = kaynak_klasorler(a.poz)
    cikti = PROJE / "overfit" / a.poz
    cikti.mkdir(parents=True, exist_ok=True)
    veri_egitim, n_egitim, n_test = egitim_olcum_verisi(veri, cikti)
    print(f"veri: {veri} | {n_egitim} egitim, {n_test} test fotografi | poz: {a.poz}")

    satirlar, kayiplar = [], {}
    (cikti / "ply").mkdir(exist_ok=True)
    for s in STRATEJILER:
        out = egit(s, veri, cikti)
        egitimde = egitimde_olc(s, out, veri_egitim, cikti)
        kayiplar[s] = egitim_kaybi(out)
        for adim in ADIMLAR:
            st = bul(out / "stats", f"val_step{adim - 1:04d}.json")
            if st is None:
                continue
            t = json.loads(st.read_text()); e = egitimde.get(adim, {})
            satirlar.append(dict(strateji=s, adim=adim, test_psnr=round(t["psnr"], 3), test_ssim=round(t["ssim"], 4),
                                 test_lpips=round(t["lpips"], 4), egitim_psnr=round(e.get("psnr", float("nan")), 3),
                                 egitim_ssim=round(e.get("ssim", float("nan")), 4), egitim_lpips=round(e.get("lpips", float("nan")), 4),
                                 fark_psnr=round(e.get("psnr", float("nan")) - t["psnr"], 3), num_gs=t.get("num_GS", 0)))
            ply = bul(out / "ply", f"point_cloud_{adim - 1}.ply")
            hedef = cikti / "ply" / f"{s}_{adim}adim.ply"
            if ply is not None and not hedef.exists():
                os.link(ply, hedef)            # kopya degil: ayni dosyaya ikinci ad, ek yer kaplamaz
    with open(cikti / "sonuclar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR); w.writeheader(); w.writerows(satirlar)
    print("\nstrateji  adim   test_PSNR  egitim_PSNR  fark   Gaussian")
    for r in satirlar:
        print(f"{r['strateji']:8s} {r['adim']:6d}   {r['test_psnr']:7.2f}   {r['egitim_psnr']:9.2f}   {r['fark_psnr']:5.2f}   {r['num_gs'] / 1e6:.2f} M")
    ciz(satirlar, kayiplar, cikti)
    print("\ngrafik:", cikti / "overfit.png")
    print("ply dosyalari:", cikti / "ply")


if __name__ == "__main__":
    main()
