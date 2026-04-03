import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset

# Твій шлях до датасету. Зверни увагу на ім'я файлу (може бути titanic.csv або Titanic-Dataset.csv)
# Я використовую стандартну назву, яку зазвичай дають на Kaggle
DATA_PATH = "/Users/ilyakhurtak/.cache/kagglehub/datasets/yasserh/titanic-dataset/versions/1/Titanic-Dataset.csv" 

def main():
    print("Завантаження даних...")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"Помилка: Файл не знайдено за шляхом {DATA_PATH}.")
        print("Будь ласка, перевір точну назву .csv файлу в цій папці.")
        return

    # Вибираємо базові фічі
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    target = 'Survived'

    X = df[features]
    y = df[target]

    print("Розбиття даних на train та test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --- Побудова ML Пайплайну ---
    numeric_features = ['Age', 'SibSp', 'Parch', 'Fare']
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_features = ['Pclass', 'Sex', 'Embarked']
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Тренування моделі
    print("Тренування моделі...")
    model.fit(X_train, y_train)

    # Збереження моделі
    joblib.dump(model, 'model.pkl')
    print("Модель успішно збережена як model.pkl")

    # --- Підготовка даних для Evidently ---
    print("Збереження датасетів та генерація звіту Evidently...")
    
    reference_data = X_train.copy()
    reference_data['target'] = y_train
    reference_data['prediction'] = model.predict(X_train)
    reference_data.to_csv('reference_data.csv', index=False)

    test_data = X_test.copy()
    test_data['target'] = y_test
    test_data['prediction'] = model.predict(X_test)
    test_data.to_csv('test_data.csv', index=False)

    # --- Генерація Evidently HTML Report ---
    report = Report(metrics=[
        DataDriftPreset(),
        ClassificationPreset()
    ])
    
    # Виконуємо аналіз
    report.run(reference_data=reference_data, current_data=test_data)
    
    # Зберігаємо у HTML
    report.save_html('monitoring_report.html')
    print("Готово! Звіт з моніторингу збережено як monitoring_report.html")

if __name__ == "__main__":
    main()