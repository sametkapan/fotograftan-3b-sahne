"""Poz klasorlerini oracle ile karsilastirir ve kamera konumlarini ustten cizer.

Kullanim (gs ortaminda, ~/proje3d/scripts icinde):
  python poz_degerlendir.py N48_colmap N48_apt N48_vggt
Grafikler: ~/proje3d/deney/grafik/poz_<ad>_<model>.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import deney

o_rec, o = deney.oku(deney.ORACLE_YOL)
tum = np.array([v["C"] for v in o.values()])
# ustten gorunus: oracle kameralarinin en az yayildigi ekseni (dikey) at
_, _, Vt = np.linalg.svd(tum - tum.mean(0))
duzlem = Vt[:2]
GRAFIK = deney.DENEY / "grafik"
GRAFIK.mkdir(parents=True, exist_ok=True)


def modeller(ad):
    sp = deney.DENEY / "poz" / ad / "sparse"
    if (sp / "images.bin").exists() or (sp / "images.txt").exists():
        return [sp]
    return sorted(p for p in sp.glob("*") if p.is_dir())


for ad in sys.argv[1:]:
    yollar = modeller(ad)
    if not yollar:
        print(f"{ad}: model yok")
    for yol in yollar:
        rec, k = deney.oku(yol)
        adlar = sorted(a for a in k if a in o)
        X = np.array([k[a]["C"] for a in adlar]); Y = np.array([o[a]["C"] for a in adlar])
        s, R, t = deney.umeyama(X, Y)
        Xh = (s * (R @ X.T)).T + t
        yaricap = np.linalg.norm(Y - Y.mean(0), axis=1).mean()
        konum = np.linalg.norm(Xh - Y, axis=1) / yaricap * 100
        aci = np.array([deney.aci_farki(o[a]["R_c2w"], R @ k[a]["R_c2w"]) for a in adlar])
        print(f"{ad}/{yol.name}: {len(adlar)} kayitli, {len(rec.points3D)} nokta | "
              f"aci medyan {np.median(aci):.2f} maks {aci.max():.2f} derece | "
              f"konum medyan %{np.median(konum):.1f}")

        p_tum, p_gt, p_es = tum @ duzlem.T, Y @ duzlem.T, Xh @ duzlem.T
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(*p_tum.T, s=4, c="0.8", label=f"oracle (tum {len(tum)} kamera)")
        for g, e in zip(p_gt, p_es):
            ax.plot([g[0], e[0]], [g[1], e[1]], c="tab:red", lw=0.8, alpha=0.6)
        ax.scatter(*p_gt.T, s=18, c="k", label="oracle (secilen kameralar)")
        ax.scatter(*p_es.T, s=18, c="tab:orange", label=f"{ad} (hizalanmis)")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{ad}: aci medyan {np.median(aci):.1f}°, konum %{np.median(konum):.1f}")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(GRAFIK / f"poz_{ad}_{yol.name}.png", dpi=150)
        plt.close(fig)
print("grafikler:", GRAFIK)
