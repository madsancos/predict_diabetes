# 🩺 Diabetes Prediction Project

Bu proje, bireylerin tıbbi parametrelerini (Glikoz, BMI, Kan Basıncı vb.) analiz ederek diyabet riskini öngören bir makine öğrenmesi modelidir. Projenin temel amacı, farklı algoritmaların performansını karşılaştırmak ve klinik destek sistemleri için en uygun modeli belirlemektir.

---

## 🏗️ Mimari ve Yöntem
Veri setinde **Stratified Split** kullanılarak sınıf dağılımı korunmuş ve **StandardScaler** ile özellikler ölçeklendirilmiştir. KNN, Karar Ağaçları ve Yapay Sinir Ağları (MLP) modelleri karşılaştırmalı olarak analiz edilmiştir.

## 📊 Performans Özeti
| Model | Test Doğruluğu |
| :--- | :--- |
| KNN (k=9) | 77.6% |
| Decision Tree (Pruned) | 74.0% |
| **MLP (Yapay Sinir Ağı)** | **79.2%** |

## 🚀 Hızlı Başlangıç

Projenin bağımlılıklarını yüklemek ve çalıştırmak için:

```bash
# Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# Modeli çalıştırın
python model.py
```
## 📥 Veri Seti Hakkında
Bu projede kullanılan `diabetes.csv` dosyası, GitHub'da yer almamaktadır. 
Projeyi çalıştırmak için:
1. Veri setini  indirin.
2. Dosyayı proje klasörünün içine yerleştirin.
---

### 👨‍💻 Geliştirici
**Serdar ÖNAL** *İnşaat Mühendisi | Yapay Zeka & Veri Bilimi Uygulayıcısı*


> *Bu çalışma, yapay zeka ve veri bilimi yetkinliklerini geliştirmek amacıyla tasarlanmış bir pratik projesidir.*