# Derin Pekiştirmeli Öğrenme ile Akıllı Trafik Işığı Optimizasyonu ve Ambulans Önceliklendirme Sistemi

## Proje Açıklaması

Bu proje, şehir içi kavşaklarda trafik yoğunluğunu azaltmak ve acil durum araçlarının geçiş önceliğini sağlamak amacıyla geliştirilmiştir. Sistem, Derin Pekiştirmeli Öğrenme (Deep Reinforcement Learning) yöntemleri kullanılarak trafik ışıklarını dinamik olarak kontrol etmektedir.

Projede DQN (Deep Q-Network) ve PPO (Proximal Policy Optimization) algoritmaları uygulanmış ve performansları sabit zamanlı trafik ışığı sistemi ile karşılaştırılmıştır.

Ayrıca görüntü işleme tabanlı ambulans tespit sistemi kullanılarak ambulansların kavşaktan daha hızlı geçmesi hedeflenmiştir.

---

## Proje Amaçları

* Trafik yoğunluğunu azaltmak
* Araç bekleme sürelerini düşürmek
* Kavşak verimliliğini artırmak
* Ambulanslara öncelik sağlamak
* DQN ve PPO algoritmalarını karşılaştırmak
* Sabit zamanlı trafik ışığı sistemi ile performans analizi yapmak

---

## Kullanılan Teknolojiler

* Python
* PyTorch
* Gymnasium
* NumPy
* Matplotlib
* Pygame
* Torchvision
* Pillow

---

## Ortam Yapısı

Kavşak dört yönlü olarak modellenmiştir:

* Doğu (East)
* Güney (South)
* Batı (West)
* Kuzey (North)

Ajan her karar adımında aşağıdaki aksiyonlardan birini seçmektedir:

| Aksiyon | Yön   |
| ------- | ----- |
| 0       | East  |
| 1       | South |
| 2       | West  |
| 3       | North |

---

## Durum Uzayı (State Space)

Ajan aşağıdaki bilgileri gözlem olarak kullanmaktadır:

* Her yöndeki araç kuyruk uzunluğu
* Toplam kuyruk uzunluğu
* Kuyruk değişim miktarı
* Geçen araç sayısı
* Ambulans varlığı
* Bekleme süresi bilgileri
* Aktif trafik ışığı fazı

---

## Ödül Fonksiyonu

Ödül sistemi aşağıdaki hedefleri desteklemektedir:

* Ambulans bulunan yöne yeşil ışık verilmesi
* Kavşaktan geçen araç sayısının artırılması
* Kuyruk uzunluklarının azaltılması
* Bekleme sürelerinin azaltılması
* Boş yönlere yeşil verilmesinin engellenmesi
* Daha yoğun yönlerin önceliklendirilmesi

---

## Kullanılan Algoritmalar

### 1. DQN (Deep Q-Network)

* Experience Replay
* Target Network
* Epsilon-Greedy Exploration
* Adam Optimizer

### 2. PPO (Proximal Policy Optimization)

* Actor-Critic Mimari
* Policy Gradient Yaklaşımı
* Clipped Objective Function
* Entropy Regularization

### 3. Sabit Zamanlı Trafik Sistemi

Karşılaştırma amacıyla klasik sabit zamanlı trafik ışığı sistemi uygulanmıştır.

Işıklar sırasıyla:

East → South → West → North

şeklinde çalışmaktadır.

---

## Kurulum

Gerekli kütüphaneleri yüklemek için:

```bash
pip install -r requirements.txt
```

---

## DQN Eğitimi

```bash
python train.py
```

Eğitim sonunda:

* dqn_traffic_model.pth
* reward grafikleri
* waiting time grafikleri

oluşturulur.

---

## PPO Eğitimi

```bash
python train_ppo.py
```

Eğitim sonunda PPO modeli ve ilgili performans grafikleri oluşturulur.

---

## Sabit Zamanlı Sistem Testi

```bash
python train_fixed_time.py
```

Bu dosya klasik trafik ışığı sisteminin performansını ölçmek için kullanılmıştır.

---

## Model Değerlendirme

```bash
python evaluate.py
```

Bu dosya eğitilmiş DQN modelini yükleyerek test senaryolarında çalıştırır.

Ölçülen metrikler:

* Ortalama Reward
* Ortalama Waiting Time
* Ortalama Ambulance Waiting Time

Sonuçlar:

```text
sonuclar/sonuclar.csv
```

dosyasına kaydedilir.

---

## Çıktılar

Proje sonunda aşağıdaki çıktılar elde edilir:

* DQN eğitim grafikleri
* PPO eğitim grafikleri
* Sabit zamanlı sistem grafikleri
* Ambulans bekleme süresi grafikleri
* Ortalama performans sonuçları
* Eğitilmiş model dosyaları (.pth)

---

## Proje Dosyaları

* train.py → DQN eğitimi
* train_ppo.py → PPO eğitimi
* train_fixed_time.py → Sabit zamanlı sistem
* evaluate.py → Model değerlendirme
* dqn_agent.py → DQN ajanı
* ppo_agent.py → PPO ajanı
* traffic_env.py → Gymnasium ortamı
* traffic_env_base.py → Trafik simülasyonu
* ambulance_detector.py → Ambulans tespit sistemi

---

