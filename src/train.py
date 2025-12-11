import pandas as pd
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Caminho do Parquet
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET_PATH = os.path.join(BASE_DIR, "data", "processed", "dataset.parquet")

def treinar_modelo():
    print("--- [ML] Iniciando Treinamento ---")
    
    # 1. Carregar Dados Otimizados
    df = pd.read_parquet(PARQUET_PATH)
    
    # 2. Separar Features (X) e Alvo (y)
    # Vamos usar o preço atual + médias móveis para prever o preço de amanhã
    features = ['close', 'open', 'high', 'low', 'volume', 'mm_7d', 'mm_21d']
    target = 'target'
    
    X = df[features]
    y = df[target]

    # 3. Split Treino/Teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # --- INÍCIO DO EXPERIMENTO MLFLOW ---
    mlflow.set_experiment("previsao_apple_v1")
    
    with mlflow.start_run():
        # Hiperparâmetros
        n_estimators = 100
        max_depth = 10
        
        # Log dos Parâmetros (Para você saber o que usou nessa versão)
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("features", features)

        # Treinar Modelo
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        
        # Prever
        predictions = model.predict(X_test)
        
        # Métricas
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)
        
        print(f"   > Modelo Treinado. MAE: {mae:.4f} | R2: {r2:.4f}")

        # Log das Métricas (Para comparar gráficos depois)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Salvar o modelo no MLflow
        mlflow.sklearn.log_model(model, "random_forest_model")
        
        print("   > Experimento registrado no MLflow com sucesso!")

if __name__ == "__main__":
    treinar_modelo()