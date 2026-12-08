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
    mode = st.radio('Origem da imagem', ['Exemplos de teste', 'Grade editável'], horizontal=True)
    input_col, result_col = st.columns([1.35, 1], gap='large')

    with input_col:
        st.subheader('Imagem de entrada')
        real = None
        if mode == 'Exemplos de teste':
            examples = artifact['examples']
            index = st.selectbox('Escolha um exemplo', range(len(examples)),
                                 format_func=lambda i: f'Exemplo {i + 1:02d}')
            example = examples[index]
            pixels = np.array(example['pixels'])
            real = example['label']
        else:
            st.caption('Preencha as células com números inteiros de 0 a 16. Use 0 para o fundo e 16 para o traço mais claro.')
            if st.button('Limpar grade', key='clear'):
                st.session_state['grid_revision'] = st.session_state.get('grid_revision', 0) + 1
            grid = pd.DataFrame(0, index=range(8), columns=[str(i) for i in range(1, 9)])
            edited = st.data_editor(
                grid, hide_index=True, width='stretch', height=322, num_rows='fixed',
                column_config={column: st.column_config.NumberColumn(
                    column, min_value=0, max_value=16, step=1, required=True,
                ) for column in grid.columns},
                key=f"grid_{st.session_state.get('grid_revision', 0)}",
            )
            pixels = edited.to_numpy(dtype=float, na_value=np.nan)

        valid = (np.isfinite(pixels).all() and (pixels == np.floor(pixels)).all()
                 and pixels.min() >= 0 and pixels.max() <= 16)
        if valid:
            preview = Image.fromarray(np.round(pixels * (255 / 16)).astype('uint8'))
            preview = preview.resize((256, 256), Image.Resampling.NEAREST)
            st.image(preview, width=252, caption='Prévia ampliada da imagem 8 × 8')

    with result_col:
        st.subheader('Predição')
        has_ink = valid and bool(pixels.any())
        if not valid:
            st.warning('Preencha todos os pixels com valores inteiros entre 0 e 16.')
        elif not has_ink:
            st.info('Preencha pelo menos uma célula antes de classificar.')

        can_predict = valid and has_ink
        signature = (mode, real, pixels.tobytes())
        if st.button('Classificar imagem', type='primary', disabled=not can_predict):
            prediction = int(artifact['model'].predict(pixels.reshape(1, 64))[0])
            st.session_state['last_prediction'] = (signature, prediction)

        previous = st.session_state.get('last_prediction')
        if can_predict and previous and previous[0] == signature:
            prediction = previous[1]
            st.metric('Dígito previsto', str(prediction))
            if real is not None:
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
