# Görsel destekli iniş: pist köşelerinden kamera pozu

Yaklaşma sırasında tek bir kamera görüntüsünden pistin 4 köşesini bulup, pistin **bilinen ölçüleri** ve kameranın **iç parametreleri** ile hava aracının piste göre konumunu ve yönelimini hesaplayan bir boru hattı. Veri Blender ile üretilen sentetik yaklaşma görüntüleridir; her görüntünün gerçek kamera pozu bilinir, bu yüzden hata metre cinsinden ölçülebilir.

```
görüntü ──► YOLO11s-pose ──► 4 köşe (piksel) ──► solvePnP (IPPE) ──► kamera konumu + yönelimi
                                   ▲                       ▲
                          pist ölçüleri (w, L)      kamera iç parametreleri (K)
```

## Yöntem
- **Veri** (`blender_pist.py`, `uret.py`): 3000 görüntü, 1280×720. Pist genişliği 23–45 m, uzunluğu 800–3000 m; eşik, orta çizgi, kenar çizgisi, nişan noktası işaretleri; rastgele zemin, güneş, pozlama; dikkat dağıtıcı olarak paralel taksi yolu, bağlantı yolları ve rastgele yollar. Kamera eşiğe 150–2500 m uzakta, 2–5° süzülme açısında, yanal sapma ve yönelim gürültüsüyle. Etiket: 4 köşenin pikseli (YOLO-pose) ve kameranın gerçek pozu (meta JSON). Bölme: 2400 eğitim / 300 doğrulama / 300 test.
- **Köşe tespiti** (`egit.py`): YOLO11s-pose, 4 anahtar nokta (yakın-sol, yakın-sağ, uzak-sağ, uzak-sol), imgsz 1280, 30 epoch, yatay çevirmede sol/sağ yer değiştirir.
- **Poz** (`poz.py`): `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE)`. Düzlemsel 4 nokta için iki çözüm döner; kamera zeminin üstünde olan ve yeniden izdüşüm hatası küçük olan seçilir.
- **Hata**: kestirilen kamera merkezi − gerçek merkez; boyuna (pist ekseni boyunca), yanal, dikey bileşenler ve yönelim farkı (derece). Mesafe aralıklarına göre ayrılır.

## Sonuçlar (test, 300 görüntü)

### 1. Geometrinin hassasiyeti (gerçek köşeler + yapay gürültü)
Gerçek köşelerle hata 0'dır (boru hattının doğruluk testi). Köşelere Gauss gürültüsü eklenince:

| köşe gürültüsü | medyan konum hatası | p90 | göreli hata (medyan) | yönelim hatası (medyan) |
|---|---|---|---|---|
| 1 px | 24.7 m | 145.9 m | %4.3 | 2.6° |
| 2 px | 51.8 m | 279.3 m | %8.4 | 5.3° |
| 4 px | 99.5 m | 688.2 m | %17.6 | 10.2° |

Hata köşe gürültüsüyle yaklaşık doğrusal büyür ve mesafe arttıkça kötüleşir (1 px'te 150–400 m: 7.7 m, 1000–2500 m: 84.4 m).

### 2. Eğitilmiş model (YOLO11s-pose)

| mesafe | poz bulunan | köşe hatası medyan / p90 | konum hatası medyan / p90 | boyuna | yanal | dikey | yönelim |
|---|---|---|---|---|---|---|---|
| tümü | 300/300 | 0.96 / 2.75 px | 22.7 / 88.5 m | 22.0 m | 1.6 m | 3.4 m | 1.55° |
| 150–400 m | 109/109 | 1.80 / 4.30 px | 14.2 / 52.0 m | 13.6 m | 1.4 m | 2.4 m | 1.72° |
| 400–1000 m | 92/92 | 0.85 / 1.69 px | 19.0 / 60.8 m | 18.4 m | 1.4 m | 2.2 m | 1.25° |
| 1000–2500 m | 99/99 | 0.68 / 1.32 px | 41.8 / 153.4 m | 41.0 m | 3.1 m | 5.2 m | 1.58° |

(boyuna/yanal/dikey/yönelim sütunları mutlak değer medyanıdır.) Göreli hata medyanı %3.65. Doğrulama kümesinde poz mAP50-95 = 1.0 çıktı; sentetik görev bu modele kolay geldi, asıl sınır geometridir.

### 3. Yönelim biliniyorsa konum (IMU / ufuk varsayımı)
`--yonelim_gurultu σ`: yönelim, gerçek yönelime eksen başına σ derece gürültü eklenerek "bilinen" kabul edilir; konum köşe ışınlarından doğrusal en küçük karelerle çözülür (1 px köşe gürültüsüyle):

| yönelim bilgisi | medyan konum hatası | göreli |
|---|---|---|
| yok (PnP) | 24.7 m | %4.3 |
| kusursuz (0°) | 9.1 m | %1.7 |
| 0.1° | 26.6 m | %4.2 |
| 0.2° | 48.9 m | %7.6 |
| 0.5° | 108.7 m | %18.0 |
| 1° | 194.1 m | %31.8 |

## Yorum
- **Hata neredeyse tamamen pist ekseni boyuncadır.** Yanal (1.6 m) ve dikey (3.4 m) hata küçük, boyuna hata büyük (22 m). Alçak süzülme açısında pist çok kısalmış (perspektif) göründüğü için uzaklık yönü zayıf gözlenir. İniş rehberliğinde kritik olan yanal sapma ve süzülme yolundan dikey sapmadır; bu ikisi iyi kestiriliyor.
- **Yakında köşe hatası büyür, uzakta geometri zayıflar.** 150–400 m'de köşeler büyük ve kısmen bulanık/omuzla karışık (1.8 px), 1000 m üstünde köşe hatası küçük (0.68 px) ama aynı piksel hatası çok daha büyük metre hatasına dönüşür.
- **Dış yönelim bilgisi ancak 0.1°'den daha iyiyse işe yarar.** 3° süzülme açısında küçük bir yunuslama hatası görüş ışınının zemini kestiği noktayı yüzlerce metre kaydırır. Bu, ufuktan yönelim projesi için bir hedef koyar: kaba bir yönelim kestirimi tek başına iniş konumunu iyileştirmez; ancak ağırlıklı bir süzgeçle (ör. Kalman) birleştirilebilir.

## Sınırlar
- Tüm sonuçlar **sentetik** veride. Gerçek görüntüde ışık, doku, atmosfer, lens bozulması ve hareket bulanıklığı farklıdır; sentetikten gerçeğe geçiş ölçülmedi.
- Kamera iç parametreleri sabit ve kusursuz biliniyor; lens bozulması yok.
- Pist düz ve dikdörtgen kabul edildi; eğimli pist, yıpranmış işaret, kar/ıslaklık yok.
- Her kare bağımsız çözüldü; zamansal süzgeç (Kalman) uygulanmadı.
- Bütün köşeler her görüntüde görünür (son yaklaşmada yakın köşelerin kadrajdan çıktığı durum modellenmedi).

## Çalıştırma
```
python uret.py --n 3000                       # Blender ile veri (data/pist)
python egit.py --name pist_yolo11s_1280_e30   # YOLO11s-pose eğitimi
python poz.py --kaynak gercek --ad gercek     # doğruluk testi
python poz.py --kaynak gurultu_1 --ad gurultu_1
python poz.py --kaynak model --weights runs/pist_yolo11s_1280_e30/weights/best.pt --ad model_yolo11s
python poz.py --kaynak gurultu_1 --yonelim_gurultu 0.1 --ad yb_gurultu_1_y0.1
```
Blender yolu `BLENDER` ortam değişkeniyle verilebilir.

| dosya | görev |
|---|---|
| `blender_pist.py` | Blender içinde sahne kurar, görüntü + köşe etiketi + poz meta verisi yazar |
| `uret.py` | Blender'ı parçalar hâlinde çağırır, yarıda kalırsa sürdürür |
| `egit.py` | veri bölmesi + YOLO-pose eğitimi |
| `poz.py` | PnP / bilinen yönelimle konum, hata ölçümü (`results/<ad>/metrics.json`) |
| `docs/tasarim.md` | tasarım notu |

## Kaynaklar
- Collins, Bartoli, "Infinitesimal Plane-Based Pose Estimation" (IPPE), IJCV 2014.
- Ultralytics YOLO11 pose.
- Ducoffe ve ark., "LARD – Landing Approach Runway Detection", 2023 (gerçek pist görüntüleri için olası doğrulama kaynağı).
