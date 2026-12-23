import numpy as np, pycolmap
from pathlib import Path
D = Path.home() / "proje3d/data"

def yukle(p):
    rec = pycolmap.Reconstruction(str(p))
    pozlar = {}
    for img in rec.images.values():
        T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        R = T.rotation.matrix(); t = np.asarray(T.translation)
        pozlar[img.name] = (R.T, -R.T @ t)          # kameradan dunyaya rotasyon, kamera merkezi
    cam = next(iter(rec.cameras.values()))
    return pozlar, cam.params[0] / cam.width, len(rec.points3D)

def hizala(X, Y, yansima=False):                    # Umeyama: Y ~ s*R*X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    E = np.eye(3)
    if not yansima and np.linalg.det(U) * np.linalg.det(Vt) < 0: E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / Xc.var(0).sum()
    return s, R, my - s * R @ mx

gt, f_gt, n_gt = yukle(D / "test_oracle/sparse/0")
print(f"oracle: {len(gt)} kamera, {n_gt} nokta, odak/genislik = {f_gt:.3f}\n")
for ad, yol in [("colmap", D / "test_colmap/sparse/0"), ("vggt", D / "test_vggt/sparse")]:
    est, f, n = yukle(yol)
    adlar = sorted(set(gt) & set(est))
    X = np.array([est[a][1] for a in adlar]); Y = np.array([gt[a][1] for a in adlar])
    yaricap = np.linalg.norm(Y - Y.mean(0), axis=1).mean()
    s, R, t = hizala(X, Y)
    konum = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1) / yaricap * 100
    aci = []
    for a in adlar:
        dR = gt[a][0].T @ (R @ est[a][0])
        aci.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    aci = np.array(aci)
    s2, R2, t2 = hizala(X, Y, yansima=True)
    konum2 = np.linalg.norm((s2 * (R2 @ X.T)).T + t2 - Y, axis=1) / yaricap * 100
    print(f"== {ad} == {len(adlar)} ortak kamera, {n} nokta, odak/genislik = {f:.3f} (oracle {f_gt:.3f})")
    print(f"  aci hatasi (derece):  medyan {np.median(aci):6.2f} | maks {aci.max():6.2f}")
    print(f"  konum hatasi (% yaricap): medyan {np.median(konum):6.2f} | maks {konum.max():6.2f}")
    print(f"  ayna testi: yansimali hizalamada medyan konum hatasi {np.median(konum2):6.2f}"
          f" (det={np.linalg.det(R2):+.0f})")
    kotu = np.argsort(-aci)[:5]
    print("  en kotu 5 kamera:", ", ".join(f"{adlar[i]}={aci[i]:.1f}°" for i in kotu), "\n")
