# 🤟 TİD Çeviri Asistanı

**Türk İşaret Dili (TİD) ⇄ Türkçe** arasında çift yönlü, gerçek zamanlı çeviri sistemi.

- **İşaret → Türkçe:** Web kamerasından MediaPipe Holistic ile el, vücut ve yüz eklem noktaları çıkarılır; GRU tabanlı bir dizi modeli işareti tanır ve cümle kurulur.
- **Türkçe → İşaret:** Yazılan metin işaret sözlüğüne eşlenir ve kayıtlı işaretler iskelet animasyonu olarak oynatılır. Sözlükte olmayan kelimeler harf harf gösterilir.

**Teknolojiler:** MediaPipe · OpenCV · PyTorch · NumPy · scikit-learn

## Mimari

```
Kamera ──► MediaPipe Holistic ──► pose (17) + eller (2×21) + yüz (40 nokta)
                                        │
                         normalize (omuz merkezi/genişliği, bilek-göreli el şekli)
                                        │
                         + yüz ifadesi özellikleri (ağız açıklığı, kaşlar, gözler)
                                        │
                    kayan pencere (30 kare) ──► BiGRU + dikkat havuzlama ──► işaret
                                        │
                    kararlılık filtresi (eşik + ardışık kare + bekleme) ──► cümle
```

### Yüz ifadesi desteği
TİD'de yüz ifadeleri (non-manual işaretler) anlam taşır: soru cümlelerinde kaş kaldırma, olumsuzlukta baş/yüz hareketi vb. Bu yüzden model yalnızca ellere bakmaz; kaş, göz ve dudak çevresindeki 40 yüz noktası ile türetilmiş 4 ifade özelliğini (ağız açıklığı, sol/sağ kaş yüksekliği, göz açıklığı) de kullanır.

### Normalizasyon
Tüm noktalar omuz orta noktasına göre ötelenip omuz genişliğine bölünür → kişinin kameraya uzaklığı ve kadrajdaki konumu sonucu etkilemez. El noktaları ayrıca bileğe göre normalize edilir, böylece el şekli bilgisi korunur.

### Türkçe → İşaret
TİD'de Türkçedeki çekim ekleri çoğunlukla ayrı işaretlenmez. Bu yüzden her kelime sözlükteki en uzun kök eşleşmesine indirgenir (`okula` → `okul`, `evde` → `ev`). Eşleşme yoksa parmak alfabesine düşülür.

## Kurulum

> MediaPipe'ın eski `solutions` API'si için **Python 3.9–3.12** gerekir (3.11 önerilir).

```bash
git clone https://github.com/nazlisu07/tid-ceviri-asistani.git
cd tid-ceviri-asistani
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

### 1) Veri toplama
Her işaret için kamera karşısında 30 kez (~1 sn) işareti yapın. Kayıt öncesi 2 sn hazırlık süresi verilir.

```bash
python -m src.collect merhaba teşekkürler evet hayır ben sen okul git --samples 30
```

- `data/sequences/<işaret>/*.npy` → eğitim verisi
- `data/signs/<işaret>.npz` → Türkçe→İşaret yönünde oynatılan referans kayıt

Parmak alfabesi için harfleri `harf_a`, `harf_b`, … adıyla kaydedebilirsiniz.

### 2) Eğitim
```bash
python -m src.train --epochs 80
```
Veri artırma (gürültü, ölçek, zaman kaydırma), etiket yumuşatma ve cosine LR kullanılır; en iyi model `models/tid_gru.pt` olarak kaydedilir ve test seti için sınıf bazlı rapor basılır.

### 3) Çeviri
```bash
python main.py isaret                         # İşaret → Türkçe (q: çıkış, c: temizle, ⌫: son kelimeyi sil)
python main.py metin "Merhaba, okula gidiyorum"  # Türkçe → İşaret
```

## Proje yapısı

```
├── main.py               # CLI: isaret / metin modları
└── src/
    ├── config.py         # Sabitler, seçilen yüz/vücut noktaları
    ├── landmarks.py      # MediaPipe çıkarımı, çizim, özellik vektörü
    ├── collect.py        # Kamera ile veri toplama
    ├── model.py          # BiGRU + dikkat sınıflandırıcı
    ├── train.py          # Eğitim ve değerlendirme
    ├── sign_to_text.py   # Gerçek zamanlı tanıma
    └── text_to_sign.py   # Metin → işaret eşleme ve animasyon
```

## Sınırlamalar ve geliştirme fikirleri
- Kelime dağarcığı kendi kaydettiğiniz işaretlerle sınırlıdır; daha geniş kapsam için [AUTSL](https://cvml.ankara.edu.tr/datasets/) gibi TİD veri setleri kullanılabilir.
- İşaret → Türkçe yönünde gloss dizisi doğrudan birleştirilir; TİD dil bilgisinden Türkçe cümleye dönüşüm için bir dil modeli eklenebilir.
