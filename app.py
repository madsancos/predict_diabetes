import streamlit as st
import numpy as np
import joblib

# -----------------------------
# 1. SAYFA AYARLARI
# -----------------------------
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Risk Prediction")
st.write("Bu uygulama, kullanıcıdan alınan sağlık verilerine göre diyabet riskini tahmin eder.")

# -----------------------------
# 2. MODEL & SCALER YÜKLEME
# -----------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("diabetes_scaler.pkl")
    model = joblib.load("diabetes_mlp_model.pkl")
    return scaler, model

scaler, model = load_artifacts()

# -----------------------------
# 3. KULLANICI GİRDİLERİ
# -----------------------------
st.subheader("📥 Hasta Bilgilerini Giriniz")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Gebelik Sayısı (Pregnancies)", 0, 20, 1)
    glucose = st.number_input("Glikoz Seviyesi (Glucose)", 0, 200, 120)
    blood_pressure = st.number_input("Kan Basıncı (Blood Pressure)", 0, 150, 70)
    skin_thickness = st.number_input("Cilt Kalınlığı (Skin Thickness)", 0, 100, 20)

with col2:
    insulin = st.number_input("İnsülin Seviyesi (Insulin)", 0, 900, 79)
    bmi = st.number_input("Vücut Kitle İndeksi (BMI)", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diyabet Soyağacı Fonksiyonu (DPF)", 0.0, 3.0, 0.5)
    age = st.number_input("Yaş (Age)", 1, 120, 30)

# 4. TAHMİN
# 4. TAHMİN
if st.button("🔍 Tahmin Yap"):
    # Feature array oluştur
    features = np.array([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, age
    ]])

    # Ölçeklendirme
    features_scaled = scaler.transform(features)

    # Tahmin (DEĞİŞKEN BURADA TANIMLANIYOR)
    prediction = model.predict(features_scaled)[0]

    # Olasılık
    try:
        probability = model.predict_proba(features_scaled)[0][1]
    except:
        probability = None

    # 5. SONUÇ GÖSTERİMİ (BUNU DA BUTONUN İÇİNE ALIN!)
    st.subheader("📊 Sonuç")

    if prediction == 1:
        st.error("⚠️ Diyabet Riski Yüksek")
    else:
        st.success("✅ Diyabet Riski Düşük")

    if probability is not None:
        st.write(f"📈 Risk Olasılığı: %{probability*100:.2f}")
        # ... risk yorumları ...

# 6. FOOTER
st.markdown("---")
st.caption("Bu uygulama yalnızca bilgilendirme amaçlıdır. Tıbbi teşhis yerine geçmez.")

# 7. İMZA (Footer'ın hemen altına ekle)
st.markdown("---")
st.markdown("""
<div style="text-align: center;">
    <p><b>Serdar ÖNAL</b><br>
    <i>İnşaat Mühendisi | Yapay Zeka & Veri Bilimi Uygulayıcısı</i><br>
    
</div>
""", unsafe_allow_html=True)