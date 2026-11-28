# Conferência dos requisitos do enunciado

O documento de referência está em `docs/enunciado.pdf`. A tabela relaciona seus requisitos aos arquivos produzidos.

| Requisito | Implementação e evidência |
|---|---|
| Escolher problema e base de dados | Classificação de sentimentos, B2W-Reviews01, manifesto e relatório |
| Definir atributos, alvo e quantidade | Somente review_text, alvo derivado de overall_rating, results/data_summary.json |
| Apresentar dois a três exemplos reais | Três exemplos em results/dataset_examples.json e no relatório |
| Preparação e limpeza | src/sentimentos/data.py e contagens no relatório |
| Balanceamento de classes | Pesos na SVM e sobreamostragem somente no treino do MLP |
| Divisão dos conjuntos | 4.000 treino, 500 validação e 500 teste, estratificados e sem textos idênticos |
| Pelo menos dois modelos da Etapa I | LinearSVC e MLPClassifier, ambos previstos para classificação |
| Tema de deep learning | MLP com três camadas ocultas de 128, 64 e 32 neurônios |
| Acurácia, precisão, revocação e F-scores | results/metrics/ e tabela do relatório |
| AUC-ROC | Scores contínuos de todos os modelos, curvas e valores reais |
| Matriz de confusão | Uma por sistema, resultados e gráfico com as sete matrizes |
| LLM em zero-shot | Qwen local sem exemplos, 500 inferências reais |
| Few-shot com 3, 5, 10 e 20 exemplos | Quatro condições, 500 inferências reais em cada uma |
| Mesmos dados na avaliação das etapas | IDs e rótulos conferidos em tests/ e run.py audit |
| Repetir as métricas da Etapa I | Todas as métricas calculadas nas cinco condições do LLM |
| Tempo por 100 amostras | Medição real e protocolo descrito no relatório |
| Custo estimado de API, se usada | Nenhuma API paga utilizada, custo de API USD 0 e limitações de custo computacional explicadas |
| Documentar prompt e versão do modelo | prompts/, config.json, assets_manifest.json e respostas brutas |
| Comparação crítica de ganhos e perdas | F1, AUC, latência, métricas por classe e bootstrap pareado |
| Pontos positivos e negativos | Discussão de representação lexical, profundidade, prompting e limitações |
| Conclusões e próximos passos | Seção específica do relatório e da apresentação |
| Relatório técnico | docs/relatorio_tecnico.pdf e fonte Markdown |
| Apresentação remota | docs/apresentacao.pptx, PDF, notas e roteiro |
| Equipe de no máximo três | Limite de integrantes estabelecido pelo enunciado |
| Datas de apresentação 02 e 04/12 | Mantidas como informação do enunciado; não foram criados eventos de calendário |

Os itens de regressão e predição não se aplicam ao problema escolhido. Por isso, MAE e MSE não são usadas para substituir as métricas de classificação.

A auditoria técnica verificável está em `results/requirements_audit.json`.
