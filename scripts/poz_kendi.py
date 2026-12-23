import os, numpy as np, deney
from pathlib import Path
ref_dir = Path.home() / "proje3d/iyilestirme/veri_colmap"
kaynak = Path(os.path.realpath(sorted((ref_dir / "images").iterdir())[0])).parent.parent
_, ref = deney.oku(ref_dir / "sparse/0")          # COLMAP: referans
_, est = deney.oku(kaynak / "sparse")             # VGGT: olculen
adlar = sorted(set(ref) & set(est))
X = np.array([est[a]["C"] for a in adlar]); Y = np.array([ref[a]["C"] for a in adlar])
s, R, t = deney.umeyama(X, Y)
yaricap = np.linalg.norm(Y - Y.mean(0), axis=1).mean()
konum = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1) / yaricap * 100
aci = np.array([deney.aci_farki(ref[a]["R_c2w"], R @ est[a]["R_c2w"]) for a in adlar])
oran = lambda k: k["K"][0, 0] / k["w"]
print("kaynak:", kaynak)
print(f"{len(adlar)} ortak kamera (COLMAP {len(ref)}, VGGT {len(est)})")
print(f"VGGT'nin COLMAP'e gore aci farki: medyan {np.median(aci):.2f}, maks {aci.max():.2f} derece")
print(f"konum farki: medyan %{np.median(konum):.2f}, maks %{konum.max():.2f} (yaricapa gore)")
print(f"odak/genislik: COLMAP {np.median([oran(ref[a]) for a in adlar]):.3f} | VGGT {np.median([oran(est[a]) for a in adlar]):.3f}")
