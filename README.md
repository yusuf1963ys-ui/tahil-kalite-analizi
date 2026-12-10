# Tek Karede Çoklu Tahıl Ayrıştırma ve Kalibrasyonsuz Kalite Derecelendirme

Sayısal Görüntü İşleme dersi kapsamında geliştirilen; fiziksel kamera düzeneği gerektirmeden açık kaynaklı tekil tahıl veri setlerinden sentetik çoklu-tane stres senaryoları üreten ve **CIELAB gölge bastırma + İçbükeylik Destekli İşaretçi Kontrollü Watershed** ile yapışık/öbekli taneleri ayrıştıran görüntü işleme projesi.

## Proje Yapısı
- `src/prepare_splits.py`: *Rice Image Dataset* (75.000 görüntü) havuzunu veri sızıntısını (*data leakage*) önleyecek şekilde çeşit bazında `%70 eğitim / %15 doğrulama / %15 test` olarak ayırır.
- `src/synthetic_generator.py`: Seyrek (`sparse`), temaslı (`touching`) ve yoğun öbekli (`clustered`) modlarda 640x640 px sentetik çoklu-tane kareleri ve piksel maskeleri üretir.
- `src/segmentation_baseline.py`: `CIELAB L*` arka plan dengeleme + Otsu eşikleme sonrasında Standart Watershed ile İçbükeylik Destekli Watershed algoritmalarını sayım hatası (MAE) üzerinden kıyaslar.
- `reports/ara_rapor_1_ciktilari/`: Test kümesi karşılaştırma tablosu (`h2_watershed_comparison.csv`) ve görsel çıktılar.

## İlk Deneysel Bulgular (H1–H2 Test Kümesi — 45 Kare)

| Senaryo (Stres Seviyesi) | Test Karesi | Standart Watershed MAE | İçbükeylik Watershed MAE | Hata Azalımı |
| :--- | :---: | :---: | :---: | :---: |
| **Seyrek (`sparse`, %0 çakışma)** | 15 | 290.80 | **42.00** | **%85.6** |
| **Temaslı (`touching`, ~%15 temas)** | 15 | 97.27 | **34.13** | **%64.9** |
| **Yoğun Öbekli (`clustered`, ~%30 öbek)** | 15 | 105.20 | **49.33** | **%53.1** |

### Görsel Karşılaştırmalar
![Seyrek Senaryo](reports/ara_rapor_1_ciktilari/h2_karsilastirma_sparse.png)
![Temaslı Senaryo](reports/ara_rapor_1_ciktilari/h2_karsilastirma_touching.png)
![Yoğun Öbekli Senaryo](reports/ara_rapor_1_ciktilari/h2_karsilastirma_clustered.png)
