import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# 1. Загрузка данных
df = pd.read_csv('titanic.csv')

# 2. Выбор признаков и целевой переменной
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
target = 'Survived'

X = df[features].copy()
y = df[target]

# 3. Предобработка
# Заполняем пропуски в Age медианой
X['Age'] = X['Age'].fillna(X['Age'].median())
# One-Hot Encoding для Sex
X = pd.get_dummies(X, columns=['Sex'], drop_first=True) 

# Сохраняем список колонок, чтобы API знал, в каком порядке подавать данные
expected_columns = X.columns.tolist()
print("Ожидаемые колонки для модели:", expected_columns)

# 4. Обучение
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print(f"Точность на тесте: {model.score(X_test, y_test):.2f}")

# 5. Сохранение модели и списка колонок
joblib.dump({'model': model, 'columns': expected_columns}, 'model.pkl')
print("Модель сохранена в model.pkl")