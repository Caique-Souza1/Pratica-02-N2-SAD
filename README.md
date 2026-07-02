# Prática 02 - N2 - ML aplicado a SAD

Projeto de Dashboard em Streamlit para previsão de variáveis alvo a partir da base `ENB2012_data.xlsx`.

## Descrição

O aplicativo `app.py` carrega a base de dados `ENB2012_data.xlsx` e permite:

- escolher a variável alvo (`Y1` ou `Y2`)
- selecionar as variáveis de entrada (`X1` até `X8`)
- treinar um modelo de regressão linear
- visualizar métricas de desempenho (`R²` e `MAE`)
- calcular previsão interativa para valores personalizados
- exibir gráficos de validação e mapa de correlação

## Requisitos

- Python 3.11 ou superior
- `venv` para ambiente virtual

## Instalação

1. Abra o terminal na pasta do projeto:
   ```powershell
   cd Pratica-02-N2-SAD
   ```

2. Crie o ambiente virtual (se ainda não existir):
   ```powershell
   python -m venv venv
   ```

3. Ative o ambiente virtual:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

4. Instale as dependências:
   ```powershell
   pip install -r requirements.txt
   ```

## Uso

Execute o Streamlit:

```powershell
streamlit run app.py
```

Acesse o dashboard no navegador pelo endereço exibido no terminal, geralmente `http://localhost:8501`.

## Arquivos

- `app.py`: aplicação Streamlit
- `ENB2012_data.xlsx`: base de dados utilizada para treino e previsão
- `requirements.txt`: dependências do projeto

## Observações

- O modelo atual é um `LinearRegression` do `scikit-learn`.
- O dashboard permite ajustar o tamanho do conjunto de teste e escolher as variáveis de entrada.
- Caso haja erro de leitura da planilha, verifique se o arquivo `ENB2012_data.xlsx` está na mesma pasta de `app.py`.
