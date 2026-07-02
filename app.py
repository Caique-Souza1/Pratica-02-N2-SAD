import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import plotly.express as px


st.set_page_config(page_title="Previsão de Y1/Y2", layout="wide")
st.title("Dashboard de Previsão com ENB2012_data")

DATA_PATH = Path(__file__).parent / "ENB2012_data.xlsx"

@st.cache_data(show_spinner=False)
def load_data(path):
    df = pd.read_excel(path)
    return df.dropna()


df = load_data(DATA_PATH)
feature_columns = [col for col in df.columns if col.startswith("X")]
target_columns = [col for col in df.columns if col.startswith("Y")]

if not target_columns:
    st.error("Nenhuma variável alvo encontrada na base de dados.")
    st.stop()

selected_target = st.sidebar.selectbox("Variável alvo", target_columns)
selected_features = st.sidebar.multiselect("Variáveis de entrada", feature_columns, default=feature_columns)

if not selected_features:
    st.sidebar.warning("Selecione pelo menos uma variável de entrada.")
    selected_features = feature_columns[:2]

st.sidebar.markdown("---")
st.sidebar.markdown("##### Configuração de modelo")
selected_test_size = st.sidebar.slider("Tamanho do conjunto de teste (%)", 10, 50, 25, step=5)

st.subheader("Visão geral dos dados")
col1, col2 = st.columns([2, 1])
with col1:
    st.dataframe(df.head(10), use_container_width=True)
with col2:
    st.metric("Linhas", f"{df.shape[0]}")
    st.metric("Características", f"{len(feature_columns)}")
    st.metric("Alvos", f"{len(target_columns)}")

st.markdown("### Estatísticas descritivas")
st.dataframe(df.describe().round(3), use_container_width=True)

X = df[selected_features]
y = df[selected_target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=selected_test_size / 100.0, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.markdown("### Desempenho do modelo")
col1, col2, col3 = st.columns(3)
col1.metric("Alvo", selected_target)
col2.metric("R²", f"{r2:.3f}")
col3.metric("MAE", f"{mae:.3f}")

coef_table = pd.DataFrame({"Feature": selected_features, "Coeficiente": model.coef_}).sort_values(by="Coeficiente", key=abs, ascending=False)
st.table(coef_table)

st.markdown("### Previsão interativa")
with st.form(key="prediction_form"):
    st.write("Informe os valores das características para calcular a previsão:")
    user_values = {}
    for feature in selected_features:
        minimum = float(df[feature].min())
        maximum = float(df[feature].max())
        step = (maximum - minimum) / 100.0 if maximum != minimum else 1.0
        user_values[feature] = st.number_input(
            feature,
            min_value=minimum,
            max_value=maximum,
            value=float(df[feature].median()),
            step=step,
            format="%.4f"
        )
    submitted = st.form_submit_button("Calcular previsão")

if submitted:
    user_df = pd.DataFrame([user_values])
    predicted_value = model.predict(user_df)[0]
    st.success(f"Valor previsto para {selected_target}: {predicted_value:.4f}")
    st.write(user_df)

st.markdown("### Gráficos de validação")
fig = px.scatter(x=y_test, y=y_pred, labels={"x": f"Real {selected_target}", "y": "Previsto"}, trendline="ols")
fig.update_layout(title=f"Real vs Previsto - {selected_target}")
st.plotly_chart(fig, use_container_width=True)

corr_fig = px.imshow(df.corr(), text_auto=True, aspect="auto", color_continuous_scale="RdBu")
fig.update_layout(title="Mapa de correlação")
st.plotly_chart(corr_fig, use_container_width=True)
