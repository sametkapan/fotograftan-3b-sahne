"""Deney sonuclarindan rapor grafiklerini uretir.

Kullanim (gs ortaminda, ~/proje3d/scripts icinde):
  python grafikler.py [--test_no 4]
Cikti: ~/proje3d/deney/grafik/
  kalite_vs_N.png   : PSNR / SSIM / LPIPS - fotograf sayisi (3 panel)
  poz_hatasi_vs_N.png: medyan aci hatasi - fotograf sayisi
  ornek_goruntuler.png: ayni test goruntusu, farkli yontem ve N
"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from PIL import Image
from pathlib import Path

DENEY = Path.home() / "proje3d/deney"
GRAFIK = DENEY / "grafik"
NLER = [3, 6, 12, 24, 48]
# renk ve isaret yontemi takip eder (siraya gore degil); isaretler renge ek ikinci kodlama
STIL = {
    "oracle":  dict(renk="#257de0", isaret="o", ad="Oracle (üst sınır)"),
    "vggt":    dict(renk="#f47230", isaret="s", ad="VGGT"),
    "colmap":  dict(renk="#00b894", isaret="^", ad="COLMAP"),
    "vggt_ba": dict(renk="#f2a600", isaret="D", ad="VGGT + BA"),
}
YAZI, IKINCIL, IZGARA = "#1a1a1a", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": IKINCIL, "axes.labelcolor": YAZI,
                     "xtick.color": IKINCIL, "ytick.color": IKINCIL, "axes.titlecolor": YAZI})


def oku():
    veri = {}
    with open(DENEY / "sonuclar.csv") as f:
        for r in csv.DictReader(f):
            veri[(r["yontem"], int(r["N"]))] = r
    return veri


def deger(veri, y, N, alan):
    r = veri.get((y, N))
    if r is None or r["durum"] != "tamam" or r.get(alan, "") == "":
        return np.nan
    return float(r[alan])


def eksen_hazirla(ax, baslik, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_xticks(NLER); ax.set_xticklabels([str(n) for n in NLER])
    ax.minorticks_off()
    ax.set_xlabel("Eğitim fotoğrafı sayısı (N)")
    ax.set_ylabel(ylabel); ax.set_title(baslik, loc="left", fontsize=11)
    ax.grid(axis="y", color=IZGARA, lw=0.8); ax.set_axisbelow(True)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)


def cizgi(ax, veri, y, alan, etiket=False):
    xs = np.array(NLER, float)
    ys = np.array([deger(veri, y, N, alan) for N in NLER])
    if np.all(np.isnan(ys)):
        return
    s = STIL[y]
    ax.plot(xs, ys, color=s["renk"], lw=2, marker=s["isaret"], ms=7,
            markeredgecolor="white", markeredgewidth=1.2, label=s["ad"])
    if etiket:  # dogrudan etiket: son gecerli noktanin yanina
        i = np.where(~np.isnan(ys))[0][-1]
        ax.annotate(s["ad"], (xs[i], ys[i]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=YAZI)


def kalite(veri, yontemler):
    fig, eksenler = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (alan, baslik, ylab) in zip(eksenler, [
            ("psnr", "PSNR (yüksek daha iyi)", "PSNR (dB)"),
            ("ssim", "SSIM (yüksek daha iyi)", "SSIM"),
            ("lpips", "LPIPS (düşük daha iyi)", "LPIPS")]):
        eksen_hazirla(ax, baslik, ylab)
        for y in yontemler:
            cizgi(ax, veri, y, alan, etiket=(alan == "psnr"))
        ax.set_xlim(2.5, 90)
    # COLMAP'in poz bulamadigi N degerlerini not et
    basarisiz = [N for N in NLER if (r := veri.get(("colmap", N))) and r["durum"] == "poz_basarisiz"]
    if basarisiz and "colmap" in yontemler:
        eksenler[0].text(0.02, 0.97, f"COLMAP N={', '.join(map(str, basarisiz))} için poz bulamadı",
                         transform=eksenler[0].transAxes, va="top", fontsize=8.5, color=IKINCIL)
    h, l = eksenler[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(GRAFIK / "kalite_vs_N.png", dpi=200); plt.close(fig)


def poz(veri, yontemler, colmap_tum=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    eksen_hazirla(ax, "Kamera pozu açı hatası (medyan, oracle'a göre)", "Açı hatası (derece, log)")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    for y in [y for y in yontemler if y != "oracle"]:
        cizgi(ax, veri, y, "aci_medyan", etiket=True)
    if colmap_tum is not None:
        ax.axhline(colmap_tum, color=STIL["colmap"]["renk"], lw=1.2, ls="--")
        ax.text(3, colmap_tum * 1.25, f"COLMAP, 292 fotoğrafın tamamı: {colmap_tum:.2f}°",
                fontsize=8.5, color=YAZI)
    ax.set_xlim(2.5, 90)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=3)
    fig.tight_layout()
    fig.savefig(GRAFIK / "poz_hatasi_vs_N.png", dpi=200); plt.close(fig)


def ornekler(yontemler, nler, test_no):
    ad = f"val_step*_{test_no:04d}.png"
    def bul(N, y):
        d = DENEY / "egitim" / f"N{N}_{y}" / "renders"
        dosyalar = sorted(d.glob(ad))
        return dosyalar[-1] if dosyalar else None
    gt = None
    for N in nler:
        for y in yontemler:
            if (p := bul(N, y)):
                im = np.asarray(Image.open(p)); gt = im[:, : im.shape[1] // 2]; break
        if gt is not None:
            break
    if gt is None:
        print("ornek render bulunamadi:", ad); return
    sutun = ["Gerçek fotoğraf"] + [STIL[y]["ad"] for y in yontemler]
    fig, eksenler = plt.subplots(len(nler), len(sutun), figsize=(2.6 * len(sutun), 1.9 * len(nler)))
    eksenler = np.atleast_2d(eksenler)
    for i, N in enumerate(nler):
        for j, baslik in enumerate(sutun):
            ax = eksenler[i, j]; ax.set_xticks([]); ax.set_yticks([])
            for k in ax.spines.values():
                k.set_visible(False)
            if j == 0:
                ax.imshow(gt); ax.set_ylabel(f"N = {N}", fontsize=10, color=YAZI)
            else:
                p = bul(N, yontemler[j - 1])
                if p:
                    im = np.asarray(Image.open(p)); ax.imshow(im[:, im.shape[1] // 2:])
                else:
                    ax.text(0.5, 0.5, "poz bulunamadı", ha="center", va="center", color=IKINCIL,
                            transform=ax.transAxes, fontsize=9)
            if i == 0:
                ax.set_title(baslik, fontsize=10)
    fig.tight_layout()
    fig.savefig(GRAFIK / "ornek_goruntuler.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_no", type=int, default=4, help="ornek gorsel icin test goruntusu sirasi")
    ap.add_argument("--colmap_tum", type=float, default=0.09, help="COLMAP'in 292 fotograftaki aci hatasi")
    a = ap.parse_args()
    GRAFIK.mkdir(parents=True, exist_ok=True)
    veri = oku()
    var = [y for y in STIL if any((y, N) in veri for N in NLER)]
    kalite(veri, var)
    poz(veri, var, a.colmap_tum)
    ornekler([y for y in ["oracle", "vggt", "colmap"] if y in var], [6, 12, 48], a.test_no)
    print("grafikler:", GRAFIK)


if __name__ == "__main__":
    main()
