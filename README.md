# Yazılım Konfigürasyon Yönetiminde (SCM) Dallanma Stratejileri ve Entegrasyon Riskleri
(Branching Strategies and Integration Risks in Software Configuration Management)

AIE 501 – Ankara Bilim Üniversitesi, Bilgisayar Mühendisliği Yüksek Lisans. IEEE konferans bildirisi için simülasyon, veri ve şekiller.

## Dizin yapısı

```
simulation/run_simulation.py   Monte Carlo modeli, CSV çıktıları üretir
simulation/make_figures.py     Şekil 1–4 (300 DPI PNG + vektörel PDF)
data/                          ham ve özet sonuç tabloları
figures/                       bildiri şekilleri
paper/                         LaTeX kaynakları (IEEEtran)
```

## Çalıştırma

```bash
python3 simulation/run_simulation.py --reps 200 --seed 20261202
python3 simulation/make_figures.py
```

Bağımlılıklar: Python ≥ 3.10, numpy, pandas, matplotlib. Rastgele sayı üreteci her
(strateji, N, olgunluk, tekrar) dörtlüsü için `default_rng([seed, s, N, m, r])` ile
tohumlandığından sonuçlar birebir tekrarlanabilir.

## Model

Zaman birimi iş günüdür (1 gün = 8 çalışma saati). Ufuk T = 60 gün (12 hafta, 6 sprint),
metriklere katılmayan 15 günlük ısınma dönemi vardır.

**İş birimi ve dal ömrü.** Her geliştirici ardışık iş birimleri üretir; geliştirme süresi
d ~ LogNormal(μ_s, CV_s). Ortalama: GitFlow 5,0; GitHub Flow 1,5; TBD 0,5·(2 − f_ff) gün.
Dal ömrü L = d + w_r + τ_ci + t_rw; burada w_r ~ Exp(inceleme süresi), τ_ci CI süresi,
t_rw çatışma çözüm süresidir. Paralel dal sayısı Little yasasıyla B̄ = Σ L_i / T.

**Birleşme çatışması.** Dal başına commit c ~ Poisson(λ_c d) + 1. Kod tabanı F(N) = F₀ + f·N
dosya, commit başına k dosya. Dalın dosya kümesi S = F(1 − e^{−kc/F}); dalın açık kaldığı
pencerede ana hatta birleşen C_w commit'in dosya kümesi U = F(1 − e^{−kC_w/F}).
Çatışmalı dosya sayısı K ~ Poisson(μ), μ = η·S·U/F; P_c = 1 − e^{−μ}.
Doymamış bölgede μ ≈ η k² λ_c² d (N−1) L / F(N), yani risk dal ömrüyle yaklaşık karesel,
ekip büyüklüğüyle doygunlaşan biçimde artar. Merge Hell: K ≥ 3.

**Yeniden işleme (rework).** R = K · r₀ · (1 + α L) · ε, ε ~ LogNormal(1; 0,5).
GitFlow'da her sprintte release dalından develop'a geri birleşme ayrıca modellenir.
Rapor: toplam kapasiteye (N·T·8 saat) oranı.

**DORA metrikleri.**
- Teslimat: GitFlow'da sprint sonunda release kesilir, s gün stabilizasyon sonrası üretime
  alınır. GitHub Flow ve TBD'de birleşmeler bir dağıtım kuyruğunda partilenir; ardışık iki
  dağıtım arası en az max(g, τ_ci) olabilir (g olgunluğa bağlı onay aralığı).
- Lead Time: commit'ler geliştirme süresine düzgün dağıldığından dal başına
  LT = t_üretim − (t_başlangıç + d/2), commit sayısıyla ağırlıklı ortalama.
- CFR: dal başına hata Λ = ρ c (1 + β L) m_s + ε_c K; kaçak hata olasılığı (1 − δ)
  (GitFlow'da ayrıca (1 − δ_stab)); kaçak hatanın arızaya dönüşme olasılığı φ.
  Partide en az bir arıza ya da altyapı kaynaklı arıza (ω) varsa dağıtım başarısız sayılır.
  TBD'de feature flag kullanılmayan artımlar için m_s = 1 + γ(1 − f_ff).

**Analitik yaklaşım.** `data/analytic_approx.csv`, aynı denklemlerin beklenen değerlerle
kapalı form hâlidir; dal ömrü varyansı (Jensen etkisi) dikkate alınmadığı için çatışma ve
rework değerlerini simülasyona göre bir miktar farklı verir.

## Parametreler

Tam liste `data/parameters.json` dosyasındadır. Parametreler varsayımsal ve
literatürdeki tipik aralıklarla tutarlı olacak biçimde seçilmiştir; empirik bir veri
setine kalibre edilmemiştir. Bildiride duyarlılık analizi önerilir.

| Olgunluk | δ (tespit) | CI (saat) | İnceleme (saat) | f_ff | g (gün) | Stabilizasyon (gün) | ω |
|---|---|---|---|---|---|---|---|
| Düşük | 0,55 | 2,0 | 16 | 0,3 | 1,0 | 3 | 0,05 |
| Orta | 0,75 | 0,75 | 6 | 0,6 | 0,25 | 2 | 0,03 |
| Yüksek | 0,90 | 0,25 | 2 | 0,9 | 0 | 1 | 0,01 |

## Veri dosyaları

- `raw_runs.csv`: koşum başına metrikler (3 × 4 × 3 × 200 = 7200 satır)
- `summary_metrics.csv`: ortalama, standart sapma ve %95 güven aralığı yarı genişliği
- `branch_lifetime_bins.csv`: dal ömrü sınıfına göre arıza taşıyan dal sayıları
- `branch_sample_rep0.csv`: her konfigürasyonun ilk tekrarına ait dal düzeyi kayıtlar
- `analytic_approx.csv`: kapalı form yaklaşım değerleri
- `composite_score.csv`: Şekil 4'teki bileşik skor
