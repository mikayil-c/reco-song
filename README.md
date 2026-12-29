# reco-song

Bu proje, Spotify çalma listelerindeki parçaların ses özelliklerinden `playlist_genre` türünü tahmin eden bir veri madenciliği çalışmasıdır. Modeller eğitim verisi üzerinde çapraz doğrulama ile karşılaştırılır; son test kümesi değerlendirme aşamasına kadar kullanılmaz.

## Proje yapısı

```text
reco-song/
├── data/
│   └── raw/
│       └── spotify_songs.csv       # Veri seti
├── reports/
│   ├── figures/                    # Analiz ve değerlendirme grafikleri (PNG)
│   └── tables/                     # Çıktı tabloları (CSV/JSON)
├── scripts/
│   ├── 01_explore.py               # Veri profili ve sınıf sayımları
│   ├── 02_explore.py               # Keşif grafikleri ve değer kontrolleri
│   ├── 03_prepare.py               # Tekrarlı kayıtları ele alma ve veri bölme özeti
│   ├── 04_models_cv.py             # Baseline ve modellerin CV karşılaştırması
│   ├── 05_final_test.py            # Seçilen modellerin kilitli testte son değerlendirmesi
│   └── 06_analysis.py              # Model/ölçekleme analizi ve hata örnekleri
├── src/
│   └── reco_song/
│       ├── __init__.py
│       ├── config.py               # Sabit rastgelelik tohumu (SEED)
│       ├── data.py                 # Veri okuma, hazırlama ve ön işleme
│       ├── evaluate.py             # CV model karşılaştırması
│       └── models.py               # Modeller ve parametre aralıkları
├── requirements.txt                # Python paket bağımlılıkları
└── README.md
```

## Başka bir bilgisayarda kurulum

### 1. Depoyu alın

Git kuruluysa:

```bash
git clone https://github.com/mikayil-c/reco-song.git
cd reco-song
```

Depoyu ZIP olarak indirdiyseniz arşivi açıp terminalde proje kök klasörüne geçin.

### 2. Python ortamı oluşturun ve paketleri kurun

Python 3.10 veya daha yeni bir sürüm gerekir. Windows PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Veri dosyasını yerleştirin

Kaggle'daki [30000 Spotify Songs veri kümesini](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs) indirin. CSV dosyasını `spotify_songs.csv` adıyla `data/raw/` klasörüne koyun. Beklenen tam yol:

```text
reco-song/data/raw/spotify_songs.csv
```

Veri kümesi Git deposuna dahil edilmez. Kaggle erişimi gerekiyorsa kendi hesabınızla indirin; ham dosyada değişiklik yapmayın.

## Çalıştırma sırası

Komutları proje kök klasöründe ve sanal ortam etkin durumdayken çalıştırın. Windows ve macOS/Linux için `python` komutu kullanılabilir:

```bash
python scripts/01_explore.py
python scripts/02_explore.py
python scripts/03_prepare.py
python scripts/04_models_cv.py
python scripts/05_final_test.py
python scripts/06_analysis.py
```

`05_final_test.py`, çapraz doğrulamayla seçilmiş ayarları yeniden eğitip test kümesini değerlendirir. Bilimsel karşılaştırmayı korumak için bu adımı yalnızca bir kez çalıştırın. `06_analysis.py` test tahminlerini tekrar üretmez; eğitim verisindeki çapraz doğrulama sonuçlarıyla analiz yapar.

## Üretilen dosyalar

Betikler grafiklerini `reports/figures/`, sayım, model ve değerlendirme çıktılarını `reports/tables/` içine kaydeder. Sonuçlar veri kümesinin sürümüne bağlıdır; kendi çalıştırmanızdan önce repoda bulunan tabloları güncellemek için betikleri sırayla çalıştırın. Rastgelelik tohumu `src/reco_song/config.py` içinde tanımlanır.

## Kullanılan araçlar

- Python; pandas, NumPy, scikit-learn, Matplotlib ve seaborn
- Projenin kodlama sürecinde OpenAI Codex AI kodlama asistanı desteği
