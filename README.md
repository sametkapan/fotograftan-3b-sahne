# Fotoğraflardan 3B Sahne: VGGT ile Kamera Pozu + 3D Gaussian Splatting

Yapay Zeka ve Uzman Sistemler (YZM 3217) dersi proje çalışması — Samet Kapan, Kastamonu Üniversitesi Bilgisayar Mühendisliği.

Bir nesnenin ya da ortamın farklı açılardan çekilmiş fotoğraflarından, içinde serbestçe gezinilebilen bir 3B sahne üretiyoruz. Projenin araştırma sorusu şu: **Klasik yöntem (COLMAP) yerine bir transformer modeli (VGGT) ile kamera pozlarını tahmin edersek, özellikle fotoğraf sayısı az olduğunda ne kazanır, ne kaybederiz?**

<!-- Gezgin videosu buraya eklenecek -->

## Nasıl çalışıyor?

```
fotoğraflar ──► kamera pozları ──────────► 3D Gaussian Splatting eğitimi ──► .ply sahne ──► gezgin (tarayıcı)
                (VGGT, COLMAP ya da          (gsplat, default / MCMC)
                 karşılaştırma için oracle)
```

1. **Kamera pozu:** Her fotoğrafın çekildiği konum ve yön. 3DGS eğitimi bunu bilmeden çalışamaz.
   - **COLMAP:** Klasik Structure-from-Motion. Fotoğraflar arasında özellik noktası eşleştirir, sonra optimizasyonla pozları bulur.
   - **VGGT:** Meta'nın önceden eğitilmiş 1 milyar parametreli transformer modeli. Tüm fotoğrafları tek seferde görüp pozları doğrudan tahmin eder. Biz VGGT'yi eğitmedik, hazır ağırlıklarını kullandık.
   - **Oracle:** Veri setinin 292 fotoğrafın tamamından hesaplanmış, neredeyse kusursuz pozları. Karşılaştırmada "doğru cevap" ve üst sınır olarak kullanılır.
2. **3D Gaussian Splatting (3DGS):** Sahneyi milyonlarca küçük, renkli, yarı saydam elipsoitle (Gaussian) temsil eder ve bunları fotoğraflara benzeyene kadar optimize eder. Uygulama olarak [gsplat](https://github.com/nerfstudio-project/gsplat) kullanıldı.
3. **Gezgin:** Eğitilen sahneyi tarayıcıda, oyunlardaki gibi nişangah ve fareyle gezmek için yazdığımız görüntüleyici (`viewer/gezgin.html`).

## Sonuçlar

### 1) Ana deney: az fotoğrafta poz kaynağının etkisi (Mip-NeRF 360 bonsai)

- **Düzenek:** 292 fotoğraftan her 8. fotoğraf (37 adet) sabit test kümesi olarak ayrıldı ve hiçbir aşamaya girmedi. Kalan 255 fotoğraftan N tanesi seçildi. Poz bu N fotoğrafla tahmin edildi, ardından aynı 3DGS eğitimi yapıldı (default strateji, 7000 adım, 1/4 çözünürlük).
- **Ölçüm:** Yöntemin kameraları oracle'ın koordinat sistemine hizalandı (Umeyama benzerlik dönüşümü). Test görüntüleri oracle pozlarından üretildi.

Test PSNR değerleri (dB, yüksek daha iyi):

| N | Oracle | VGGT | VGGT + BA | COLMAP |
|---|---|---|---|---|
| 3 | 12,72 | 11,32 | 10,79 | başarısız |
| 6 | 15,66 | 13,07 | 13,07 | başarısız |
| 12 | 19,05 | 14,57 | 15,02 | 9,85 (12 fotoğrafın 7'si) |
| 24 | 23,35 | 16,17 | başarısız | 10,87 |
| 48 | 27,83 | 19,21 | başarısız | 10,62 |

Öne çıkanlar:
- **COLMAP az fotoğrafta çöküyor.** N ≤ 6'da hiç poz bulamadı. N = 12–48'de ise pozları 35–140° hatalı. 292 fotoğrafın tamamıyla hatası 0,09°.
- **VGGT her N'de çalışıyor.** Açı hatası 0,8–2,3° aralığında.
- **Ama bu küçük hata bile kaliteyi sınırlıyor.** N = 48'de VGGT, oracle'ın 8,6 dB gerisinde.

Grafikler `sonuclar/bonsai/` klasöründe (`kalite_vs_N.png`, `poz_hatasi_vs_N.png`, `ornek_goruntuler.png`).

### 2) Kendi çekimimiz: 40 fotoğraf (iPhone 13)

35 eğitim ve 5 test fotoğrafı; fotoğraflar kişisel olduğu için depoda yok.

| Koşu | Poz | Strateji, adım | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| A | VGGT | default, 15k | 15,11 | 0,315 | 0,547 |
| B | VGGT | default, 30k | 14,61 | 0,285 | 0,534 |
| C | VGGT | default, 30k, poz iyileştirmesiz | 15,05 | 0,292 | 0,549 |
| D | VGGT | MCMC, 30k | 17,15 | 0,338 | 0,413 |
| E | VGGT | MCMC, 30k, bilateral grid | 15,74 | 0,332 | 0,455 |
| F | COLMAP | MCMC, 30k | **19,68** | **0,646** | **0,226** |

- **Bol fotoğrafta COLMAP kazanıyor.** 40 fotoğrafın 40'ını da kaydetti ve en iyi sonucu verdi.
- **VGGT ile COLMAP arasındaki açı farkı medyan 0,70°.** Bu küçük fark yaklaşık 2,5 dB kayıp getiriyor.
- **MCMC stratejisi default'tan belirgin şekilde iyi.** Gaussian sayısını sınırladığı için floater denen havada asılı lekeler azalıyor.

### 3) Overfitting analizi

COLMAP pozlarıyla default ve MCMC, 1k / 3k / 7k / 15k / 30k. adımlarda hem eğitim hem test fotoğraflarında ölçüldü (`sonuclar/kendi_cekim/overfit.png`).

- **Default:** Test PSNR'ı 3000. adımda en yüksek değerine ulaşıyor (19,56), 30.000'de 18,69'a düşüyor. Aynı sürede eğitim PSNR'ı 38,6'ya çıkıyor. Bu açık bir overfitting.
- **MCMC:** Ezberlemeyi yavaşlatıyor ama durdurmuyor. En yüksek test değeri 7000. adımda (20,31).
- **Göz ile ölçütler:** Ply dosyaları gözle incelendiğinde göz LPIPS ile aynı fikirde, PSNR ile değil.
  - Default'ta en iyi görüntü 7000. adımda.
  - MCMC görsel olarak çok daha temiz.

Bu analize göre uygulamanın varsayılanı **MCMC, 15.000 adım** seçildi.

### 4) Poz kaynağı karşılaştırması: VGGT, COLMAP, LoopMap

Aynı 40 fotoğraf ve aynı eğitim ayarıyla üç poz kaynağı kıyaslandı (`scripts/loopmap_kiyas.py`, sonuçlar `sonuclar/kendi_cekim/loopmap_sonuclar.csv`).

**Ayarlar:** MCMC, 15.000 adım, `pose_opt` kapalı, seed 42. 35 eğitim, 5 test fotoğrafı.

**LoopMap pozları:** [FeedForward-for-LichtFeld-Studio](https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio) ile ayrı bir ortamda üretildi. Bu depo LoopMap'in kodunu, ağırlıklarını ya da çıktılarını içermez.

| Yöntem | Poz süresi | Poz bulunan kare | Başlangıç noktası | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| VGGT | 87 sn | 40/40 | 100.000 | 17,65 | 0,392 | 0,522 |
| COLMAP | 1077 sn | 40/40 | 32.047 | **20,12** | **0,677** | 0,241 |
| LoopMap | 68 sn | 40/40 | 100.000 | 19,47 | 0,591 | **0,236** |

- **LoopMap COLMAP'e çok yaklaşıyor.** PSNR'da 0,65 dB geride, LPIPS'te ise neredeyse eşit. Pozları COLMAP'ten yaklaşık 16 kat hızlı çıkarıyor.
- **VGGT'ye göre büyük fark var.** PSNR +1,8 dB.
- **Poz süreleri farklı koşullarda ölçüldü:**
  - LoopMap: Windows, ekran kartı
  - VGGT: WSL, ekran kartı
  - COLMAP: WSL, işlemci (6 iş parçacığı)

  Model yükleme süreleri dahil.
- **Test kümesi küçük:** 5 fotoğraf; küçük farklar dikkatle yorumlanmalı.

## Klasör yapısı

Bu depo `~/proje3d` klasörünün kendisidir. Betikler yolları `~/proje3d` altında arar.

```
proje3d/
├── README.md
├── LICENSE
├── scripts/
│   ├── deney.py              # ana deney: N × {oracle, vggt, vggt_ba, colmap}, sabit test kümesi
│   ├── poz_degerlendir.py    # poz hatalarının oracle'a göre ölçümü ve kuşbakışı çizimler
│   ├── grafikler.py          # kalite_vs_N, poz_hatasi_vs_N, ornek_goruntuler grafikleri
│   ├── poz_karsilastir.py    # erken dönem poz karşılaştırma denemesi
│   ├── uygulama.py           # Gradio arayüzü: fotoğraf yükle → VGGT → gsplat → gezgin
│   ├── iyilestirme.py        # kendi çekim üzerinde A–F ayar karşılaştırması
│   ├── poz_kendi.py          # kendi çekimde VGGT ile COLMAP pozlarının karşılaştırması
│   ├── overfit.py            # adım sayısı × strateji overfitting analizi, adlandırılmış .ply'ler
│   └── loopmap_kiyas.py      # kendi çekimde VGGT, COLMAP ve LoopMap pozlarının karşılaştırması
├── viewer/gezgin.html        # nişangahlı, fareyle yön verilen 3DGS görüntüleyici
├── patches/                  # gsplat ve VGGT kodunda yaptığımız değişiklikler (git diff)
├── envs/                     # conda ortamlarının tam listesi
└── sonuclar/                 # CSV'ler ve grafikler
```

Depoya girmeyenler (`.gitignore`):
- `data/` (bonsai veri seti)
- `repos/` (gsplat ve VGGT kaynak kodu)
- `deney/`, `iyilestirme/`, `overfit/`, `uygulama/` (eğitim çıktıları)
- `.ply` dosyaları ve kendi fotoğraflarımız

## Ortam

Proje şu ortamda geliştirildi:
- **İşletim sistemi:** Windows 11 üzerinde WSL2, Ubuntu 24.04.
- **Ekran kartı:** NVIDIA RTX 5060 Ti 16 GB. Blackwell mimarisi, `sm_120`.
- **CUDA:** 12.8.

Birbiriyle uyumsuz paket sürümleri gerektiği için dört ayrı conda ortamı var:

| Ortam | İçerik | Neden ayrı? |
|---|---|---|
| `gs` | PyTorch 2.11 (cu128), gsplat (kaynaktan derlendi), pycolmap | ana eğitim ve ölçüm ortamı |
| `vggt` | PyTorch 2.11 (cu128), VGGT, pycolmap 3.10, pyceres, LightGlue | VGGT eski numpy/pycolmap sürümleri istiyor |
| `colmap` | COLMAP 4.2.1 (conda-forge) | sistem paketlerinden bağımsız COLMAP |
| `app` | Gradio 6, Pillow, pillow-heif | arayüz; eğitimi diğer ortamların Python'u ile alt süreç olarak başlatır |

Ortamların tam paket listeleri `envs/*.yml` dosyalarında.

## Kurulum (özet)

1. **WSL2 + Ubuntu 24.04:** Windows tarafında NVIDIA sürücüsü yüklü olmalı. WSL içinde CUDA 12.8 toolkit kurulur.
2. **Miniforge:** Kurulduktan sonra ortamlar oluşturulur:
   ```bash
   for e in gs vggt colmap app; do conda env create -f envs/$e.yml; done
   ```
   `envs/*.yml` dosyaları kullandığımız paket sürümlerinin tam kaydıdır. Bazı paketler PyPI'da yok, git'ten kuruldu:
   - `gs` ortamında: `fused-ssim`, `fused-bilagrid` (gsplat `examples/requirements.txt` dosyasından)
   - `vggt` ortamında: `lightglue`

   Bu satırlar `conda env create` sırasında hata verirse silinip ilgili paketler kendi depolarından kurulmalı. gsplat'in `examples/requirements.txt` dosyası torch'u eski bir sürüme sabitlediği için biz torch satırlarını çıkarıp kurduk.
3. **Kaynak kodlar:** `repos/` altına klonlanır ve değişikliklerimiz uygulanır. Kullandığımız commit'ler `patches/SURUMLER.txt` dosyasında.
   ```bash
   mkdir -p repos && cd repos
   git clone --recursive https://github.com/nerfstudio-project/gsplat.git
   git clone https://github.com/facebookresearch/vggt.git
   (cd gsplat && git checkout <SURUMLER.txt'teki commit> && git apply ../../patches/gsplat.patch)
   (cd vggt   && git checkout <SURUMLER.txt'teki commit> && git apply ../../patches/vggt.patch)
   ```
4. **gsplat'i derlemek:** `gs` ortamında yapılır. RTX 50 serisi için `TORCH_CUDA_ARCH_LIST="12.0"`. Başka bir kart için kendi mimari numarası yazılır; örneğin RTX 30 serisi için `8.6`. Derleme yaklaşık 1,5 saat sürdü.
   ```bash
   conda activate gs && cd repos/gsplat
   export TORCH_CUDA_ARCH_LIST="12.0"
   MAX_JOBS=6 pip install --no-build-isolation -v .
   ```
   `envs/gs.yml` ve `envs/vggt.yml` dosyalarından gsplat ve vggt satırları çıkarıldı, çünkü ikisi de yukarıdaki gibi kaynaktan kurulur.
5. **Veri:** Mip-NeRF 360 bonsai sahnesi `data/mipnerf360/bonsai` altına indirilir. VGGT-1B ağırlıkları ilk çalıştırmada Hugging Face'ten otomatik iner.

**Gerekli donanım:**
- **VGGT:** VGGT-X makalesine göre 20 fotoğrafta 5,6 GB ekran kartı belleği kullanıyor; fotoğraf arttıkça artıyor.
- **3DGS eğitimi (1 milyon Gaussian):** 8 GB ve üzeri öneriliyor.
- **Gezgin:** Herhangi bir bilgisayarda çalışır.

## Çalıştırma

```bash
conda activate gs && cd ~/proje3d/scripts
python deney.py                  # ana deney (uzun sürer; biten koşuları atlar)
python poz_degerlendir.py        # poz hataları
python grafikler.py              # grafikler
python iyilestirme.py            # kendi çekimde A–F (son uygulama klasörünü kullanır)
python overfit.py                # overfitting analizi (varsayılan: COLMAP pozları)

conda activate app
python uygulama.py               # sonra tarayıcıda: http://localhost:7860
```

**Gezgini tek başına kullanmak:** `viewer/gezgin.html` dosyasını Chrome ya da Edge'de açıp bir `.ply` dosyasını sürükleyip bırakın.

Kontroller:
- **Fare:** Bakış yönü.
- **W / S:** Nişangaha doğru ileri / geri.
- **A / D:** Yana kayma.
- **Space / C:** Yukarı / aşağı.
- **Shift:** Basılıyken hızlı.
- **Tekerlek:** Yakınlaştırma. Tekerleğe basmak ya da `1` tuşu 1×'e döndürür.
- **R:** Başa dön.
- **U:** Yukarı eksenini değiştir.
- **H:** Yardım.

Çizim için internetten [Spark](https://sparkjs.dev) kütüphanesini yükler.

## Sınırlılıklar

- **Tek sahne:** Ana deney yalnızca bonsai sahnesinde yapıldı.
- **Az test fotoğrafı:** Kendi çekimdeki test kümesi 5 fotoğraf; 0,5 dB'lik farklar dikkatle yorumlanmalı.
- **Test ölçütlerinin kapsamı:** Test fotoğrafları çekim rotası üzerinde. Rotadan uzak açılardaki kaliteyi, örneğin floater'ları, ölçütler göremiyor; gözle inceleme gerekiyor.
- **LPIPS değerleri:** Kullanılan ağa ve çözünürlüğe bağlı olduğu için başka makalelerin değerleriyle doğrudan kıyaslanamaz.
- **VGGT + BA:** Bellek sorunları nedeniyle ince izleme (fine tracking) kapatılıp sorgu noktası 2048'e indirildi; buna rağmen N ≥ 24'te tamamlanamadı.

## Lisans

Bu depodaki kod [MIT lisansı](LICENSE) ile açıktır. Kullanılan araçların kendi lisansları geçerlidir: gsplat, VGGT, COLMAP, Spark ve Mip-NeRF 360 veri seti. Bu depo onların kodunu ya da ağırlıklarını içermez, yalnızca bizim değişikliklerimizi diff olarak içerir.

LoopMap ve çıktıları yalnızca ticari olmayan araştırma amaçlı kullanılabilir. Karşılaştırmada FeedForward (J. Trapani, GPL-3.0), LoopMap (arXiv:2612.10865), VGGT-Ω ve DINOv3 kullanılmıştır.

## Kaynaklar

- Kerbl vd., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023.
- Ye vd., *gsplat: An Open-Source Library for Gaussian Splatting*, 2024. https://github.com/nerfstudio-project/gsplat
- Wang vd., *VGGT: Visual Geometry Grounded Transformer*, CVPR 2025. https://github.com/facebookresearch/vggt
- Schönberger ve Frahm, *Structure-from-Motion Revisited* (COLMAP), CVPR 2016.
- Barron vd., *Mip-NeRF 360*, CVPR 2022 (veri seti).
- Kheradmand vd., *3D Gaussian Splatting as Markov Chain Monte Carlo*, NeurIPS 2024 (MCMC stratejisi).
- Spark (World Labs), tarayıcıda 3DGS çizimi. https://sparkjs.dev
- *Structure-from-Motion by Looping a Feedforward Transformer* (LoopMap), arXiv:2612.10865, 2026.
- J. Trapani, FeedForward for LichtFeld Studio. https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio
