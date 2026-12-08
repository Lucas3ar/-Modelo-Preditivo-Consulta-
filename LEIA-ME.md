# Reconhecimento de dígitos manuscritos

Projeto final de Fundamentos e Técnicas em Ciência de Dados (TAD0204). A tarefa é prever um dígito de 0 a 9 a partir de uma imagem de 8 × 8 pixels. O Canvas e a explicação do pipeline estão no começo do notebook.

## Arquivos

| Arquivo | Conteúdo |
| --- | --- |
| `reconhecimento_de_digitos.ipynb` | Canvas, exploração, treino, validação cruzada, avaliação no teste, análise de erros e exportação. |
| `app.py` | Interface Streamlit para classificar exemplos de teste e imagens preenchidas em uma grade. |
| `modelo.joblib` | Pipeline treinado no notebook, com métricas e exemplos para o app. |
| `requirements.txt` | Dependências do app. |

## Rodar o app no Windows

Extraia o projeto e dê dois cliques em `Executar_Streamlit.cmd`. Ele usa o Python instalado e abre o app no navegador. Mantenha a janela do terminal aberta enquanto usa o app.

Se preferir rodar pelo PowerShell, abra-o na pasta extraída e execute:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

O Streamlit mostra o endereço local no terminal. Em **Exemplos de teste**, escolha uma imagem e clique em **Classificar imagem** para comparar a previsão com o rótulo real. Em **Grade editável**, monte uma imagem de 8 × 8 usando intensidades de 0 a 16. A aba **Avaliação** mostra as métricas e a matriz de confusão.

O app já vem com o modelo treinado. Para reproduzir o treinamento, abra o notebook no [Google Colab](https://colab.research.google.com/), use **Ambiente de execução → Executar tudo** e baixe o novo `modelo.joblib` no painel **Arquivos**. Coloque-o na mesma pasta de `app.py`.

## Referência

Alpaydin, E. e Kaynak, C. (1998). *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository, CC BY 4.0. [DOI do conjunto original](https://doi.org/10.24432/C50P49) · [Subconjunto `load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
