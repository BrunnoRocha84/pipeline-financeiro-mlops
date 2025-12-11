from src.etl import extrair_dados, transformar_dados
from src.train import treinar_modelo

def main():
    print("=== PIPELINE END-TO-END INICIADO ===")
    
    # 1. Pipeline de Dados
    # Vamos usar AAPL (Apple) para teste, mas poderia ser PETR4.SA
    extrair_dados(ticker="AAPL") 
    transformar_dados()
    
    # 2. Pipeline de ML
    treinar_modelo()
    
    print("=== PIPELINE FINALIZADO ===")
    print("Execute 'mlflow ui' no terminal para ver os resultados.")

if __name__ == "__main__":
    main()