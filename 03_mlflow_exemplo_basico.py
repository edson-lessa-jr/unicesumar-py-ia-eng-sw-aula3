import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

# Dados sintéticos
np.random.seed(42)
X = np.random.rand(100, 1) * 10  # feature
y = 3.0 * X.squeeze() + 5.0 + np.random.randn(100)  # alvo com ruído

mlflow.set_experiment("exemplo_aula3_deploy_mlops")

with mlflow.start_run():
    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)

    # Log de parâmetro, métrica e modelo
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mse", mse)

    mlflow.sklearn.log_model(model, "modelo")

    print(f"Treino concluído. MSE = {mse:.4f}")
    print("Modelo registrado no diretório 'mlruns'.")

# Para visualizar os experimentos:
# mlflow ui
# (e abrir http://127.0.0.1:5000 no navegador)
