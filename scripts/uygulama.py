"""Fotograflardan 3B sahne: VGGT ile kamera pozu + gsplat ile 3D Gaussian Splatting.

Calistirma (app ortaminda):
  python ~/proje3d/scripts/uygulama.py
Sonra Windows'ta tarayicida: http://localhost:7860
Egitim bitince sahne, sayfaya gomulu "gezgin" goruntuleyicisinde acilir
(viewer/gezgin.html: nisangah + fareyle yon + tekerlekle yakinlastirma). .ply ayrica indirilebilir.
"""
import os, re, subprocess, time, json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

try:  # iPhone HEIC fotograflari icin
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

H = Path.home()
PROJE = H / "proje3d"
VGGT_PY = H / "miniforge3/envs/vggt/bin/python"
GS_PY = H / "miniforge3/envs/gs/bin/python"
VGGT_DIR = PROJE / "repos/vggt"
GSPLAT_EX = PROJE / "repos/gsplat/examples"
ISLER = PROJE / "uygulama"
GEZGIN_DIR = Path(__file__).resolve().parent.parent / "viewer"   # gezgin.html burada
MAKS_KENAR = 1280          # fotograflar en fazla bu boyuta kucultulur


# ---------------------------------------------------------------- yardimcilar
def fotograflari_hazirla(dosyalar, hedef):
    """Telefon yonunu (EXIF) duzeltir, kucultur, 0000.jpg ... olarak kaydeder."""
    hedef.mkdir(parents=True)
    for i, f in enumerate(sorted(dosyalar, key=lambda f: Path(f).name)):
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        im.thumbnail((MAKS_KENAR, MAKS_KENAR), Image.LANCZOS)
        im.save(hedef / f"{i:04d}.jpg", quality=95)


def ply_nokta_sayisi(yol):
    """PLY basligindan nokta sayisini okur (dosya yoksa 0)."""
    try:
        with open(yol, "rb") as f:
            for satir in f:
                s = satir.decode("ascii", "ignore").strip()
                if s.startswith("element vertex"):
                    return int(s.split()[-1])
                if s == "end_header":
                    break
    except FileNotFoundError:
        pass
    return 0


def ilerleme(log):
    """gsplat egitim logundaki son 'adim/toplam' degerini bulur."""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 4000))
            son = f.read().decode("utf-8", "ignore")
    except FileNotFoundError:
        return None
    eslesmeler = re.findall(r"(\d+)/(\d+) \[", son)
    return (int(eslesmeler[-1][0]), int(eslesmeler[-1][1])) if eslesmeler else None


def log_sonu(log, n=15):
    try:
        satirlar = Path(log).read_text(errors="ignore").replace("\r", "\n").splitlines()
        return "\n".join(satirlar[-n:])
    except FileNotFoundError:
        return ""


def gezgin_html(ply_yolu=None):
    """Sahneyi sayfaya gomulu gezginde gosteren HTML (iframe) ve yeni sekme baglantisi."""
    if ply_yolu is None:
        return ("<div style='height:640px;display:flex;align-items:center;justify-content:center;"
                "border:1px dashed #888;border-radius:8px;color:#888'>"
                "Eğitim bitince 3B sahne burada açılacak.</div>")
    goreli = Path(ply_yolu).resolve().relative_to(ISLER.resolve())
    adres = "/gezgin/gezgin.html?ply=" + quote("/isler/" + goreli.as_posix(), safe="/")
    return (f"<iframe src='{adres}' style='width:100%;height:640px;border:0;border-radius:8px' "
            f"allow='fullscreen'></iframe>"
            f"<p style='margin-top:6px'><a href='{adres}' target='_blank'>Gezgini yeni sekmede tam ekran aç ↗</a> "
            f"· Sahneye tıklayınca fare kilitlenir, <b>Esc</b> ile bırakılır.</p>")


def baslat(komut, log, cwd=None):
    f = open(log, "w")
    return subprocess.Popen([str(c) for c in komut], stdout=f, stderr=subprocess.STDOUT, cwd=cwd)



# ---------------------------------------------------------------- ana is akisi
def olustur(dosyalar, adim, strateji, poz_iyilestir):
    if not dosyalar or len(dosyalar) < 3:
        yield "En az 3 fotoğraf yükleyin.", gezgin_html(), None
        return
    adim = int(adim)
    d = ISLER / datetime.now().strftime("%Y%m%d_%H%M%S")
    t0 = time.time()
    sure = lambda: f"{time.time() - t0:.0f} sn"

    yield f"1/3 Fotoğraflar hazırlanıyor ({len(dosyalar)} adet)...", gezgin_html(), None
    fotograflari_hazirla(dosyalar, d / "images")

    # --- 1) VGGT ile kamera pozlari
    for esik in (2.0, 1.0):
        log = d / f"vggt_esik{esik}.log"
        p = baslat([VGGT_PY, "demo_colmap.py", "--scene_dir", d, "--conf_thres_value", esik], log, cwd=VGGT_DIR)
        while p.poll() is None:
            yield (f"2/3 VGGT kamera pozlarını tahmin ediyor... ({sure()})\n"
                   "İlk adımda model diskten yükleniyor, 1-2 dakika sürebilir."), gezgin_html(), None
            time.sleep(2)
        nokta = ply_nokta_sayisi(d / "sparse/points.ply")
        if p.returncode == 0 and nokta >= 1000:
            break
    if p.returncode != 0 or not (d / "sparse/images.bin").exists():
        yield f"VGGT başarısız oldu.\n\n```\n{log_sonu(log)}\n```", gezgin_html(), None
        return

    # --- 2) gsplat egitimi (tek bir fotograf kalite olcumu icin ayrilir)
    cikti = d / "egitim"
    log = d / "egitim.log"
    p = baslat([GS_PY, "simple_trainer.py", strateji, "--data_dir", d, "--data_factor", "1",
                "--result_dir", cikti, "--max_steps", adim, "--test_every", 100000,
                "--eval_steps", adim, "--save_steps", adim, "--ply_steps", adim, "--save_ply",
                "--disable_viewer", "--disable_video", *(["--pose_opt"] if poz_iyilestir else [])],
               log, cwd=GSPLAT_EX)
    while p.poll() is None:
        il = ilerleme(log)
        yuzde = f" %{100 * il[0] / il[1]:.0f}" if il else ""
        yield f"3/3 3B sahne eğitiliyor{yuzde} ({sure()})", gezgin_html(), None
        time.sleep(2)
    ckpt = sorted((cikti / "ckpts").glob("*.pt"))
    if p.returncode != 0 or not ckpt:
        yield f"Eğitim başarısız oldu.\n\n```\n{log_sonu(log)}\n```", gezgin_html(), None
        return

    kalite = ""
    stats = sorted((cikti / "stats").glob("val_step*.json"))
    if stats:
        st = json.loads(stats[-1].read_text())
        kalite = f"\n\nEğitime katılmayan 1 fotoğrafta: PSNR {st['psnr']:.1f} dB, SSIM {st['ssim']:.2f} (kaba bir kalite göstergesi)."
    ply = sorted((cikti / "ply").glob("*.ply"))
    if not ply:
        yield f"Eğitim bitti ama .ply dosyası bulunamadı.\n\n```\n{log_sonu(log)}\n```", gezgin_html(), None
        return
    yield (f"Tamamlandı ({sure()}). Sağdaki gezginde sahneye tıklayıp gezinebilirsiniz "
           f"(yüklenmesi birkaç saniye sürebilir).{kalite}\n\nKlasör: `{d}`", gezgin_html(ply[-1]), str(ply[-1]))


# ---------------------------------------------------------------- arayuz
with gr.Blocks(title="Fotoğraftan 3B Sahne") as demo:
    gr.Markdown("# Fotoğraftan 3B Sahne\n"
                "Bir nesnenin ya da ortamın farklı açılardan çekilmiş fotoğraflarını yükleyin. "
                "Kamera pozları **VGGT** (transformer) ile tahmin edilir, sahne **3D Gaussian Splatting** ile eğitilir.\n\n"
                "**İyi sonuç için:** 15-50 fotoğraf, nesnenin etrafında dolaşarak çekin; ardışık kareler "
                "%60-80 örtüşsün, bulanık kare olmasın, sahnede hareket eden bir şey olmasın.")
    with gr.Row():
        with gr.Column(scale=1):
            dosyalar = gr.File(label="Fotoğraflar", file_count="multiple", file_types=["image", ".heic"], type="filepath")
            strateji = gr.Radio(["mcmc", "default"], value="mcmc", label="Yoğunlaştırma stratejisi",
                                info="mcmc: deneyde en iyi sonuç (daha az leke). default: orijinal 3DGS.")
            adim = gr.Slider(5000, 30000, value=15000, step=1000, label="Eğitim adımı (15000 önerilir: overfitting analizine göre en iyi denge)")
            poz_iyilestir = gr.Checkbox(value=False, label="Kamera pozlarını eğitim sırasında iyileştir (pose_opt, deneyde ölçülebilir katkısı olmadı)")
            dugme = gr.Button("3B sahneyi oluştur", variant="primary")
            durum = gr.Markdown("Fotoğrafları yükleyip düğmeye basın.")
            ply = gr.File(label="Sahne dosyası (.ply) - indir")
        with gr.Column(scale=2):
            goruntu = gr.HTML(gezgin_html(), label="3B sahne (gezgin)")
            gr.Markdown("**Kontroller:** fare = bakış, W/S = nişangaha doğru ileri/geri, A/D = yana, "
                        "Space/C = yukarı/aşağı, Shift = hızlı, tekerlek = yakınlaştır, tekerleğe bas veya 1 = 1×, "
                        "R = başa dön, U = yukarı ekseni, H = yardım. Önceki sahneleri açmak için "
                        "[gezgini ayrı açıp](/gezgin/gezgin.html) `.ply` dosyasını sürükleyebilirsiniz.")
    dugme.click(olustur, [dosyalar, adim, strateji, poz_iyilestir], [durum, goruntu, ply])

if __name__ == "__main__":
    ISLER.mkdir(parents=True, exist_ok=True)
    # Gradio arayuzunu bir FastAPI sunucusuna bagliyoruz; boylece ayni adresten
    #   /gezgin/...  -> viewer klasoru (gezgin.html)
    #   /isler/...   -> egitim ciktilari (.ply dosyalari)
    # da sunulabiliyor. Gezgin .ply dosyasini bu adresten indirip aciyor.
    sunucu = FastAPI()
    sunucu.mount("/gezgin", StaticFiles(directory=GEZGIN_DIR, html=True), name="gezgin")
    sunucu.mount("/isler", StaticFiles(directory=ISLER), name="isler")
    sunucu = gr.mount_gradio_app(sunucu, demo, path="/", allowed_paths=[str(ISLER)])
    print("Uygulama hazir: http://localhost:7860")
    uvicorn.run(sunucu, host="0.0.0.0", port=7860)
