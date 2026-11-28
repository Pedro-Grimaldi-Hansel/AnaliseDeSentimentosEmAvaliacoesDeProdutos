# Como o projeto foi feito passo a passo

Este guia explica o trabalho para que você consiga executá-lo, entender as escolhas e defender os resultados. O objetivo é prever se uma avaliação de compra expressa sentimento negativo ou positivo. A comparação envolve uma SVM, uma rede neural profunda MLP e um modelo de linguagem Qwen.

## 1. Traduzir o enunciado em um experimento

O PDF exige escolher um problema e uma base, implementar pelo menos dois modelos da Etapa I e compará-los a um LLM por prompting. Como SVM e MLP estão na lista de classificação, escolhemos esses dois. O MLP possui três camadas ocultas e fornece a componente de deep learning.

A Etapa II usa o mesmo problema e o mesmo teste com cinco condições: nenhum exemplo, 3, 5, 10 e 20 exemplos no prompt. Não treinamos o LLM. Os exemplos alteram seu contexto de entrada, mantendo os pesos congelados.

O relatório e os slides apresentam resultados reais, incluindo casos em que o LLM perde desempenho. Um trabalho científico não precisa demonstrar que a rede mais profunda sempre vence.

## 2. Obter os dados reais

Arquivo responsável: `scripts/bootstrap_assets.py`.

A base B2W-Reviews01 contém 132.373 avaliações e 14 colunas, incluindo o texto e a nota. O script baixa o CSV do repositório oficial, registra a revisão Git e calcula o SHA256. Esse hash funciona como uma impressão digital do arquivo. O manifesto permite conferir se outra execução usa os mesmos dados.

Não foi necessário fazer scraping, criar questionários ou gerar avaliações artificiais. O CSV entregue está em `data/raw/B2W-Reviews01.csv`. O arquivo realmente baixado usa vírgula como separador, embora o README da fonte mencione ponto e vírgula para importação em planilhas.

O mesmo script baixa o modelo público Qwen quantizado e o executável oficial do llama.cpp para Windows. As revisões e hashes estão em `assets_manifest.json`.

## 3. Criar o alvo de classificação

Arquivo responsável: `src/sentimentos/data.py`.

A nota original fornece um rótulo indireto:

| Nota original | Alvo |
|---|---|
| 1 ou 2 | 0, negativo |
| 3 | excluída do estudo binário |
| 4 ou 5 | 1, positivo |

O modelo recebe **somente o texto**. Dar a nota como entrada revelaria a resposta desejada e invalidaria a avaliação. Campos como recomendação a um amigo também ficam fora das entradas.

Essa regra tem limites. Um consumidor pode escrever um elogio e atribuir nota baixa por engano, ou falar bem do produto e reclamar da entrega. Essas inconsistências fazem parte da discussão do trabalho.

## 4. Limpar os textos

A função `clean_text` normaliza Unicode, decodifica entidades HTML, remove tags HTML, substitui URLs e e-mails, reduz espaços e converte letras para minúsculas. Acentos, pontuação e palavras de negação são preservados. Não removemos stopwords, pois “gostei” e “não gostei” têm sentidos opostos.

Todos os sistemas recebem no máximo os primeiros 600 caracteres. Isso controla o custo do LLM e mantém a informação de entrada comparável. A limitação também é documentada, pois o final de uma avaliação longa pode ser importante.

Após excluir vazios e notas neutras, agrupamos textos idênticos já cortados. Se um grupo possui rótulos opostos, removemos o grupo inteiro. Para os demais, mantemos apenas um representante. O resumo da limpeza está em `results/data_summary.json`.

## 5. Separar os conjuntos

Selecionamos uma amostra estratificada de 5.000 textos, preservando aproximadamente a proporção de positivos e negativos. Usamos a semente 42 para tornar o sorteio repetível.

| Conjunto | Quantidade | Finalidade |
|---|---:|---|
| Treino | 4.000 | ajustar vocabulário e pesos, escolher exemplos do LLM |
| Validação | 500 | escolher hiperparâmetros e a época do MLP |
| Teste | 500 | medir o desempenho após fechar as escolhas |

Os arquivos ficam em `data/processed/`. IDs e hashes não se repetem entre os três conjuntos. A divisão não impede que o mesmo consumidor ou produto apareça em conjuntos diferentes; isso é uma limitação explícita.

## 6. Transformar texto em números com TF-IDF

Arquivo responsável: `src/sentimentos/train.py`.

SVM e MLP precisam de vetores numéricos. O TF-IDF atribui pesos a palavras e pares de palavras. Termos frequentes num texto, mas pouco comuns no corpus, podem receber maior peso. O projeto usa até 6.000 atributos, unigramas e bigramas, frequência mínima de dois documentos e normalização L2.

O vocabulário é aprendido com os 4.000 textos de treino. Validação e teste passam apenas por `transform`. Ajustar o vocabulário no conjunto completo permitiria usar informação da distribuição de teste no treinamento.

## 7. Treinar a SVM

A SVM linear aprende uma fronteira de decisão entre avaliações negativas e positivas. Avaliamos três valores de C: 0,1, 1 e 10. O maior F1 macro de validação escolhe o modelo final.

O conjunto tem mais positivos. Por isso, `class_weight="balanced"` aumenta o peso relativo dos negativos no objetivo de treinamento. Validação e teste não são balanceados artificialmente.

O arquivo `models/classifiers/svm.joblib` contém o TF-IDF e a SVM, de modo que a demonstração reproduz o pré-processamento numérico usado no experimento. O score contínuo da SVM vem de `decision_function` e serve para AUC. Ele não é uma probabilidade.

## 8. Treinar a rede neural profunda

A arquitetura é:

```text
6.000 atributos TF-IDF
    128 neurônios com ReLU
     64 neurônios com ReLU
     32 neurônios com ReLU
      1 saída sigmoide
```

São três camadas ocultas, além da entrada e da saída. Cada neurônio combina entradas por pesos e viés e aplica uma ativação. A saída indica a preferência pela classe positiva. A retropropagação calcula como alterar os pesos para reduzir o erro.

Usamos Adam, taxa de aprendizagem 0,001, lotes de 128 e regularização L2. O MLP do projeto não utiliza dropout. Antes do treinamento, a classe negativa é sobreamostrada no treino até igualar a positiva. Esse procedimento repete exemplos reais, sem criar avaliações sintéticas.

Testamos alpha 0,0001 e 0,001. Em cada época, medimos F1 macro na validação e guardamos uma cópia do melhor modelo. O treino para após sete épocas sem melhoria ou ao chegar a 50 épocas. A escolha usa validação, nunca o teste. O checkpoint escolhido pode pertencer a uma época anterior à última executada.

O histórico está em `results/mlp_training_history.csv`. O gráfico de perda de treino e validação ajuda a identificar overfitting. O pipeline final fica em `models/classifiers/mlp.joblib`.

## 9. Executar o LLM local

Arquivo responsável: `src/sentimentos/llm.py`.

Usamos Qwen2.5-0.5B-Instruct com quantização Q4_K_M, que reduz a memória necessária. É um modelo pequeno para permitir execução em CPU. O llama.cpp abre um servidor temporário somente no computador, em `127.0.0.1`. O script inicia e encerra esse processo automaticamente.

O prompt pede a classificação em português e define a resposta como `0` ou `1`. Em zero-shot, há apenas instrução e avaliação. Em few-shot, aparecem avaliações de treino com suas respostas antes do texto a classificar.

A seleção fixa escolhe 20 exemplos de treino de 30 a 180 caracteres, alternando negativo e positivo. As condições de 3, 5 e 10 exemplos usam o início dessa mesma lista. Textos curtos completos mantêm o contexto dentro do limite sem cortar o sentido dos exemplos.

Os arquivos em `prompts/` contêm a instrução, os exemplos com seus IDs e os cinco prompts. `{{TEXTO_DA_AVALIACAO}}` é o local substituído pelo texto de cada amostra. Os exemplos não incluem casos do teste.

## 10. Obter o score do LLM para AUC

O LLM gera um único token, `0` ou `1`, com temperatura zero. A gramática impede outras respostas. O código verifica que os dois rótulos são tokens únicos e recupera seus logaritmos de probabilidade.

O score positivo é a probabilidade de `1` normalizada entre os dois rótulos. O mesmo acréscimo de logit é aplicado a ambos para garantir que apareçam no retorno de probabilidades. Como o acréscimo é igual, ele cancela na normalização. O código falha se faltar algum score, em vez de inventar um número.

Esse score permite variar o limiar e calcular a curva ROC. Ele não é uma estimativa calibrada de confiança. A decisão final usa score maior ou igual a 0,5. As respostas completas são armazenadas em `results/llm_raw/`.

## 11. Avaliar os sete sistemas

Arquivos responsáveis: `metrics.py` e `analysis.py`.

Os modelos usam exatamente as mesmas 500 avaliações de teste. Calculamos acurácia, precisão, revocação, F1 por classe, F1 macro, F1 ponderado, AUC-ROC e matrizes de confusão. O JSON de cada modelo inclui precisão e revocação das duas classes.

F1 macro é a medida principal porque trata positivo e negativo com o mesmo peso. Uma previsão sempre positiva teria acurácia de 70,6%, mas seria inútil para encontrar reclamações.

Os intervalos de 95% usam 1.000 reamostragens bootstrap do teste. Para comparar modelos, sorteamos os mesmos índices de teste para ambos, preservando o pareamento. Se o intervalo da diferença contém zero, a diferença pontual não é evidência clara de superioridade. Esse procedimento não substitui repetir treinos com várias sementes.

As cinco condições do LLM foram fixadas antes da avaliação. O maior resultado observado no teste é uma descrição; escolher um prompt para implantação exigiria validação independente. Não se deve ajustar o prompt olhando os erros de teste e continuar usando esse teste como se fosse novo.

## 12. Medir tempo e custo

O tempo de SVM e MLP inclui transformação TF-IDF e predição, com mediana de cinco lotes depois de aquecimento. Para o LLM, somamos as latências reais das requisições HTTP locais e convertemos para segundos por 100 textos. O carregamento do modelo é registrado separadamente.

O LLM reutiliza o prefixo de instruções e exemplos em cache. Esse é um cenário de várias classificações consecutivas com o mesmo prompt. O relatório explica que lotes supervisionados e consultas sequenciais têm protocolos diferentes.

Não há cobrança de API porque a inferência é local. CPU, energia e armazenamento têm custo, mas não foram convertidos em dinheiro sem medição. Zero custo de API não significa execução gratuita em todos os sentidos.

## 13. Ler as saídas

| Arquivo | O que conferir |
|---|---|
| `results/comparison.csv` | tabela resumida dos sete sistemas |
| `results/metrics/*.json` | métricas completas e tempo de cada sistema |
| `results/all_predictions.csv` | todas as previsões lado a lado |
| `results/error_examples.json` | exemplos reais de erros |
| `results/paired_comparisons.json` | diferenças e intervalos pareados |
| `results/model_selection.json` | tentativas e escolhas de hiperparâmetros |
| `results/figures/` | gráficos usados no relatório e nos slides |
| `results/requirements_audit.json` | conferência automatizada da entrega |

Na matriz de confusão, as linhas são os rótulos reais e as colunas são as previsões. A ordem é negativo e positivo. A diagonal contém os acertos.

## 14. Reproduzir e demonstrar

Na pasta `RNA/analiseDeSentimentosEmAvaliacoesDeProdutos`, execute:

```powershell
# Exemplo de inferência
.\.venv\Scripts\python.exe run.py predict --text "Não funciona e veio quebrado."

# Demonstração interativa
.\.venv\Scripts\python.exe scripts/demo.py

# Testes e auditoria
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe run.py audit

# Recalcular gráficos e relatório a partir das previsões existentes
.\.venv\Scripts\python.exe run.py analyze
.\.venv\Scripts\python.exe run.py report

# Repetir o experimento inteiro
.\.venv\Scripts\python.exe run.py all
```

Em outro computador, instale Python 3.12 e execute `preparar_ambiente.ps1`. Caso não seja encontrado, informe `-PythonPath 'C:\caminho\python.exe'`. O processo baixa somente os dados públicos e os componentes de inferência. Os resultados já entregues podem ser lidos sem executar nada.

O cache do LLM verifica a configuração, os dados, o prompt e os hashes dos componentes. Para repetir a medição, mova `results/llm_raw/` para um backup e rode `llm` novamente. Não apague os resultados anteriores sem necessidade.

## 15. Atualizar a apresentação

A apresentação pronta está em `docs/apresentacao.pptx` e pode ser editada diretamente no PowerPoint ou LibreOffice. Neste computador, o auxiliar local `scripts/build_slides.mjs` lê os mesmos resultados usados pelo relatório e cria slides, notas e PDF. Ele depende de um ambiente local de exportação e fica fora do Git, junto com os demais auxiliares locais de slides. A etapa `all` só chama esse exportador quando seus arquivos locais estão disponíveis.

Para regenerar os slides neste computador:

```powershell
.\gerar_apresentacao.ps1
```

O exportador mantém versões anteriores durante a validação e só atualiza `docs/apresentacao.pptx` quando a exportação é aprovada. Em uma cópia obtida pelo Git, use a apresentação pronta; o experimento, os gráficos e o relatório funcionam sem os auxiliares de slides.

Os scripts versionados em `scripts/` são `bootstrap_assets.py`, necessário para obter os dados e componentes do experimento, e `demo.py`, que permite testar os modelos de forma interativa.

A cópia em PDF espelha as imagens renderizadas dos slides para preservar o layout. O conteúdo editável e as notas do apresentador ficam no PowerPoint.

## 16. Preparar a defesa

Leia o relatório e use o roteiro para explicar: o problema, o significado dos rótulos, a limpeza, a separação dos dados, os dois modelos supervisionados, as cinco condições do LLM, os resultados e suas limitações. Na demonstração, digite dois ou três textos novos. Exemplos novos servem para ilustrar o uso, não para substituir a avaliação das 500 amostras.

O roteiro acompanha a sequência do experimento: definição do problema, preparação dos dados, modelos, avaliação e interpretação dos resultados.
