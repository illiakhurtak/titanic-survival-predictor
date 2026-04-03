import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢", layout="centered")

# Завантаження моделі (з кешуванням, щоб не вантажити її щоразу)
@st.cache_resource
def load_model():
    if os.path.exists('model.pkl'):
        return joblib.load('model.pkl')
    else:
        return None

model = load_model()

st.title("🚢 Прогноз виживання на Титаніку")

if model is None:
    st.error("Модель не знайдено! Спочатку запусти `python train.py`, щоб згенерувати `model.pkl`.")
    st.stop()

st.markdown("Введіть дані пасажира, щоб дізнатися його шанси на виживання.")

# Створюємо форму для вводу даних
with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        pclass = st.selectbox("Клас квитка (Pclass)", [1, 2, 3], index=2, help="1 = Перший, 2 = Другий, 3 = Третій")
        sex = st.selectbox("Стать", ["male", "female"], format_func=lambda x: "Чоловіча" if x == "male" else "Жіноча")
        age = st.number_input("Вік", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        embarked = st.selectbox("Порт посадки", ["C", "Q", "S"], index=2, help="C = Cherbourg, Q = Queenstown, S = Southampton")

    with col2:
        sibsp = st.number_input("Кількість братів/сестер/дружин на борту (SibSp)", min_value=0, max_value=10, value=0)
        parch = st.number_input("Кількість батьків/дітей на борту (Parch)", min_value=0, max_value=10, value=0)
        fare = st.number_input("Вартість квитка (Fare)", min_value=0.0, max_value=600.0, value=32.2)

    submitted = st.form_submit_button("Зробити прогноз")

if submitted:
    # Збираємо вхідні дані у DataFrame
    input_data = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Embarked': [embarked]
    })

    # Робимо прогноз
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.divider()
    
    # Виводимо результат
    if prediction == 1:
        st.success(f"🎉 **Прогноз:** Пасажир, швидше за все, **ВИЖИВЕ**.")
        st.info(f"Ймовірність виживання: {probability[1]:.2%}")
    else:
        st.error(f"💀 **Прогноз:** Пасажир, швидше за все, **НЕ ВИЖИВЕ**.")
        st.info(f"Ймовірність загибелі: {probability[0]:.2%}")

st.divider()
st.caption("📊 Щоб перевірити показники моделі та дрифт даних (Data Drift), відкрий згенерований файл `monitoring_report.html` у своєму браузері.")