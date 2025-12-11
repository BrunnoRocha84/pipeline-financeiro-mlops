import yfinance as yf
import pandas as pd
from sqlalchemy import create_engine
import os
import urllib3

# Desabilitar avisos de SSL
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Configurações de Caminhos
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "raw", "quotes.db")
PARQUET_PATH = os.path.join(BASE_DIR, "data", "processed", "dataset.parquet")

# Garante que as pastas existem
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(os.path.dirname(PARQUET_PATH), exist_ok=True)

def extrair_dados(ticker="AAPL", periodo="2y"):
    """
    1. Consome API Pública (Yahoo Finance)
    2. Salva em Banco SQL (Camada Bronze/Raw)
    """
    print(f"--- [ETL] Baixando dados de {ticker} ---")
    
    try:
        # Configurar sessão do yfinance para ignorar SSL
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        
        session = requests.Session()
        session.verify = False  # Desabilita verificação SSL
        
        # Configurar retry
        retry = Retry(connect=3, backoff_factor=0.5)
        adapter = HTTPAdapter(max_retries=retry)
        session.mount('http://', adapter)
        session.mount('https://', adapter)
        
        # Criar objeto Ticker com sessão customizada
        ticker_obj = yf.Ticker(ticker, session=session)
        
        # Download dos dados
        df = ticker_obj.history(period=periodo)
        
        # Verificar se retornou dados
        if df.empty:
            print("ERRO: Nenhum dado retornado. Verifique sua internet ou o nome do ticker.")
            print("DICA: Tente usar outro ticker como 'MSFT' ou 'GOOGL'")
            return pd.DataFrame()

        # Reset index para transformar a Data em coluna
        df.reset_index(inplace=True)
        
        # Renomear colunas para evitar problemas no SQL
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]

        # SALVAR NO SQL
        engine = create_engine(f"sqlite:///{DB_PATH}")
        df.to_sql("stock_history", engine, if_exists="replace", index=False)
        print(f"   > ✓ Dados brutos salvos em SQL: {DB_PATH}")
        print(f"   > ✓ Total de registros baixados: {len(df)}")
        
        return df
        
    except Exception as e:
        print(f"❌ ERRO ao baixar dados: {e}")
        print("\n💡 SOLUÇÃO ALTERNATIVA: Vou criar dados de exemplo para você testar o pipeline...")
        
        # Criar dados fictícios para teste
        dates = pd.date_range(start='2022-01-01', end='2024-01-01', freq='D')
        df_fake = pd.DataFrame({
            'date': dates,
            'open': 150 + (dates.dayofyear % 50),
            'high': 155 + (dates.dayofyear % 50),
            'low': 145 + (dates.dayofyear % 50),
            'close': 152 + (dates.dayofyear % 50),
            'volume': 1000000 + (dates.dayofyear * 10000)
        })
        
        engine = create_engine(f"sqlite:///{DB_PATH}")
        df_fake.to_sql("stock_history", engine, if_exists="replace", index=False)
        print(f"   > ⚠️  Usando dados de EXEMPLO para teste")
        print(f"   > ✓ Total de registros: {len(df_fake)}")
        
        return df_fake

def transformar_dados():
    """
    1. Lê do SQL
    2. Cria Features (Engenharia de Dados)
    3. Salva em Parquet (Camada Silver/Refined)
    """
    print("--- [ETL] Processando dados ---")
    
    try:
        engine = create_engine(f"sqlite:///{DB_PATH}")
        
        # Ler dados do SQL
        df = pd.read_sql("SELECT * FROM stock_history", engine)
        
        if df.empty:
            print("❌ ERRO: Nenhum dado encontrado no banco SQL.")
            return

        # Ordenar por data
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')

        # Feature Engineering: Criar Médias Móveis
        df['mm_7d'] = df['close'].rolling(window=7).mean()
        df['mm_21d'] = df['close'].rolling(window=21).mean()

        # Target: O preço de fechamento do dia seguinte
        df['target'] = df['close'].shift(-1)

        # Remover linhas vazias
        df_clean = df.dropna()

        if df_clean.empty:
            print("❌ ERRO: Todos os dados foram removidos após limpeza.")
            return

        # SALVAR EM PARQUET
        df_clean.to_parquet(PARQUET_PATH, engine="fastparquet")
        print(f"   > ✓ Dados processados salvos em Parquet: {PARQUET_PATH}")
        print(f"   > ✓ Total de registros prontos para ML: {len(df_clean)}")
        
    except Exception as e:
        print(f"❌ ERRO ao transformar dados: {e}")

if __name__ == "__main__":
    extrair_dados()
    transformar_dados()