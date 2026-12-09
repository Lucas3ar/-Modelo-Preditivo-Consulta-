from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from PIL import Image


MODEL_PATH = Path(__file__).resolve().with_name('modelo.joblib')
MODEL_VERSION = '1.8.0'

st.set_page_config(page_title='Reconhecedor de dígitos', page_icon='🔢', layout='wide')
st.markdown('''
    <style>
      .block-container {max-width: 1080px; padding-top: 2.8rem; padding-bottom: 3rem;}
      [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
      [data-testid="stImage"] img {border-radius: 10px;}
    </style>
''', unsafe_allow_html=True)
st.title('Reconhecedor de dígitos')
st.markdown('Teste como um modelo classifica imagens de **0 a 9** em uma grade de **8 × 8 pixels**.')


@st.cache_resource(show_spinner=False)
def load_artifact(path, modified_at):
    return joblib.load(path)


if not MODEL_PATH.is_file():
    st.error('Arquivo modelo.joblib ausente. Execute o notebook e coloque o arquivo exportado ao lado de app.py.')
    st.stop()

if sklearn.__version__ != MODEL_VERSION:
    st.error(f'O modelo requer scikit-learn {MODEL_VERSION}. Instale as versões do requirements.txt.')
    st.stop()

artifact = load_artifact(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
explore, evaluate = st.tabs(['Testar o modelo', 'Avaliação'])

with explore:
    input_col, result_col = st.columns([1.35, 1], gap='large')

    with input_col:
        st.subheader('Imagem de entrada')
        examples = artifact['examples']
        index = st.selectbox(
            'Escolha um exemplo de teste',
            range(len(examples)),
            format_func=lambda i: f'Exemplo {i + 1:02d}',
        )

        example = examples[index]
        pixels = np.array(example['pixels'])
        real = example['label']

        preview = Image.fromarray(
            np.round(pixels * (255 / 16)).astype('uint8')
        )
        preview = preview.resize((256, 256), Image.Resampling.NEAREST)
        st.image(preview, width=252, caption='Prévia ampliada da imagem 8 × 8')

    with result_col:
        st.subheader('Predição')

        if st.button('Classificar imagem', type='primary'):
            prediction = int(artifact['model'].predict(pixels.reshape(1, 64))[0])
            st.session_state['last_prediction'] = (index, prediction)

        previous = st.session_state.get('last_prediction')
        if previous and previous[0] == index:
            prediction = previous[1]
            st.metric('Dígito previsto', str(prediction))
            st.write(f'Dígito real **{real}**')

            if prediction == real:
                st.success('O modelo acertou este exemplo.')
            else:
                st.warning('O modelo errou este exemplo.')

with evaluate:
    st.subheader('Resultado no conjunto de teste')
    model_col, accuracy_col, f1_col = st.columns(3)
    model_col.metric('Modelo selecionado', artifact['model_name'])
    accuracy_col.metric('Acurácia', f"{100 * artifact['accuracy']:.2f}%".replace('.', ','))
    f1_col.metric('F1 macro', f"{artifact['f1_macro']:.4f}".replace('.', ','))
    st.caption(f"O teste final contém {artifact['test_size']} imagens. O F1 macro dá o mesmo peso a cada classe.")

    st.subheader('Comparação por validação cruzada')
    comparison = pd.DataFrame(artifact['comparison']).set_index('Modelo').round(4)
    st.dataframe(comparison, width='stretch')

    st.subheader('Matriz de confusão')
    st.caption('As linhas são os dígitos reais. As colunas são as previsões. A diagonal mostra os acertos.')
    matrix = pd.DataFrame(artifact['matrix'], index=range(10), columns=[str(i) for i in range(10)])
    st.dataframe(matrix, width='stretch', height=389)
    st.markdown('Fonte dos dados [UCI Machine Learning Repository](https://doi.org/10.24432/C50P49).')
