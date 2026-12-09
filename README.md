# Reconhecimento de dígitos manuscritos

Projeto final de Fundamentos e Técnicas em Ciência de Dados (TAD0204). O modelo classifica um dígito de 0 a 9 em uma imagem de 8 × 8 pixels. A comparação entre KNN, SVM e um modelo de referência usou validação cruzada. O SVM selecionado acertou 358 de 360 imagens do conjunto de teste, com 99,44% de acurácia e F1 macro de 0,9944.

## Notebook

O notebook contém o Canvas, a análise dos dados, o treino, a avaliação e a exportação do pipeline usado no app.

[Abrir o notebook no Google Colab](https://colab.research.google.com/github/Lucas3ar/-Modelo-Preditivo-Consulta-/blob/main/reconhecimento_de_digitos.ipynb)

## App Streamlit

Clone o repositório ou extraia o ZIP. No Windows, dê dois cliques em `Executar_Streamlit.cmd`. Com Python instalado, também é possível executar os comandos abaixo no terminal, dentro da pasta do projeto.

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

O app já vem com o pipeline treinado em `modelo.joblib`. Escolha um exemplo de teste e clique em Classificar imagem. Compare o dígito previsto com o real. A aba Avaliação mostra as métricas e a matriz de confusão.

Para uma demonstração sem Python ou servidor, abra `Reconhecedor_de_digitos.html` em um navegador. A versão HTML usa os parâmetros do mesmo SVM.

## Fonte dos dados

O projeto usa 1.797 imagens da base *Optical Recognition of Handwritten Digits*, de E. Alpaydin e C. Kaynak, distribuídas no scikit-learn pela função `load_digits()`. [Base original da UCI](https://doi.org/10.24432/C50P49) · [Documentação do scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
