# Tasarım: görsel destekli iniş (pist köşelerinden 6-serbestlik-dereceli poz)

**Amaç.** Yaklaşma sırasında tek bir kamera görüntüsünden, pistin bilinen boyutlarını kullanarak hava aracının piste göre konumunu (boyuna / yanal / dikey) ve yönelimini kestirmek; hatayı mesafeye göre ölçmek.

**Kapsam dışı.** Gerçek uçuş verisiyle doğrulama (elimizde pozu etiketli gerçek yaklaşma görüntüsü yok), kontrol döngüsü/otopilot, gece–sis–yağmur koşulları.

**Kısıtlar.** Tek RTX 4060 Laptop (8 GB); veri sentetik (Blender Cycles); pist ölçüleri ve kamera iç parametreleri bilinir kabul edilir.

## Yaklaşımlar
1. **Köşe anahtar noktası + PnP (seçildi).** YOLO11s-pose pistin 4 köşesini bulur, `cv2.solvePnP` (IPPE, düzlemsel) pozu geometrik olarak çözer. Ağ yalnızca 2B işi öğrenir; geometri açık ve denetlenebilir. Hata kaynağı ayrıştırılabilir (köşe hatası → poz hatası).
2. **Doğrudan poz regresyonu (CNN → x, y, z, açılar).** Tek adımda; fakat kamera iç parametresi ve pist boyu değişince genellemez, hatası açıklanamaz. Seçilmedi.
3. **Kenar çizgisi + kaybolma noktası (klasik).** Öğrenmesiz; ama dikkat dağıtıcı taksi yolları ve düşük kontrastta kırılgan. Seçilmedi; ileride karşılaştırma tabanı olabilir.

## Veri
`blender_pist.py`: 3000 görüntü (1280×720, sabit K). Rastgele: pist genişliği 23–45 m, uzunluğu 800–3000 m, zemin dokusu, güneş, pozlama, omuz şeridi, paralel taksi yolu ve yollar. Kamera: eşiğe 150–2500 m (log-düzgün), süzülme açısı 2–5°, yanal sapma σ=%3·mesafe, yönelim gürültüsü (yunuslama ±3°, sapma ±4°, yatış ±8°). Bölme sabit: 0–2399 eğitim, 2400–2699 doğrulama, 2700–2999 test.
