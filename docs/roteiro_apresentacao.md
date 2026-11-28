# Roteiro para apresentar o trabalho

Duração prevista: 12 a 15 minutos. O roteiro segue a sequência dos 16 slides e inclui uma demonstração dos classificadores. As notas também estão no PowerPoint.

## Slide 1 - Análise de sentimentos em avaliações de produtos

Apresentar o objetivo: comparar uma SVM, uma rede profunda e um LLM na mesma tarefa e nos mesmos dados. A entrega responde às duas etapas do enunciado. A apresentação dura aproximadamente 12 a 15 minutos.

## Slide 2 - O problema de classificação

Explicar o alvo: notas 1 e 2 geram negativo e 4 e 5 geram positivo. Nota 3 fica fora deste estudo. A nota não entra como atributo. Ela apenas fornece a resposta de referência. Sentimento sobre produto e experiência de compra pode divergir da nota.

## Slide 3 - Dados reais em português

A base B2W possui 132.373 avaliações coletadas na Americanas entre janeiro e maio de 2018. O CSV possui 14 colunas. Usamos somente o texto, com a nota para construir o alvo. IDs e hashes rastreiam as amostras. Os dados já foram baixados. Os três exemplos exigidos aparecem completos no relatório e no JSON de exemplos.

## Slide 4 - Limpeza e controle de duplicatas

Explicar a ordem: removemos textos vazios, notas neutras, grupos com rótulos opostos e duplicatas. O hash considera o texto já cortado em 600 caracteres. Mantemos negações e acentos. A amostra é sorteada após a limpeza. A regra fixa de limpeza global define o benchmark, sem ajustar pesos de modelos ao teste.

## Slide 5 - Treino, validação e teste separados

Treino ajusta o vocabulário e os pesos e fornece exemplos ao LLM. Validação escolhe C, alpha e o checkpoint do MLP. Teste mede o resultado após as escolhas. Não há textos idênticos entre conjuntos. A divisão é estratificada, com semente 42. O mesmo usuário ou produto pode reaparecer, uma limitação.

## Slide 6 - Dois modelos da Etapa I

SVM e MLP estão previstos no enunciado para classificação. Ambos recebem a mesma representação TF-IDF. A SVM é linear e o MLP aprende relações não lineares. As configurações foram selecionadas pela validação. Os resultados de teste ainda não aparecem nesta etapa de escolha.

## Slide 7 - A componente de deep learning

Descrever como cada camada aplica pesos e viés seguidos de ativação. Três camadas ocultas usam ReLU. A saída sigmoide representa preferência pela classe positiva. A retropropagação e Adam atualizam 778.497 parâmetros. L2 e parada por validação controlam sobreajuste. O modelo não usa dropout.

## Slide 8 - LLM com zero-shot e few-shot

O Qwen2.5-0.5B-Instruct Q4_K_M roda localmente em CPU. Os pesos ficam congelados. A lista fixa de 20 exemplos vem só do treino e as condições usam prefixos da lista. Temperatura zero, saída de um token e gramática permitem 0 ou 1. Recuperamos probabilidades dos dois rótulos para AUC. Mais exemplos não significa treinamento adicional dos pesos.

## Slide 9 - Resultados nas mesmas 500 avaliações

Os valores são reais. Precisão, revocação e F1 positivo usam a classe positiva. F1 macro dá o mesmo peso a positivo e negativo. O relatório também inclui métricas por classe, F1 ponderado, precisão média e intervalos. Observar que 5-shot e 10-shot empataram no F1, e a AUC é maior em 5-shot.

## Slide 10 - F1 macro e incerteza da amostra

As barras mostram intervalos bootstrap de 95% com mil reamostragens do teste. A diferença entre MLP e SVM é pequena e o intervalo pareado inclui zero. Os intervalos não medem variação entre sementes e listas de exemplos. As cinco condições do LLM foram fixadas, sem escolher o prompt a partir do teste.

## Slide 11 - AUC e F1 mostram aspectos diferentes

AUC usa o ranking dos scores em todos os limiares. F1 usa as decisões no limiar fixado. O score da SVM é a função de decisão, o do MLP é a saída positiva e o do LLM é a probabilidade condicional entre tokens 0 e 1. Não alegamos calibração. O LLM tem AUC elevada sem superar o F1 do MLP neste teste.

## Slide 12 - Quais erros os modelos cometem

Linhas são rótulos reais e colunas são previsões, na ordem negativo e positivo. O mesmo teste possui 147 negativos e 353 positivos. O LLM com exemplos priorizou a recuperação de negativos, mas classificou mais positivos como negativos. Não é possível concluir qualidade apenas pela acurácia.

## Slide 13 - Tempo por 100 textos e custo

SVM e MLP incluem TF-IDF e usam mediana de cinco lotes após aquecimento. LLM usa soma de requisições locais sequenciais e cache de prefixo. Carga inicial está separada. Esse protocolo precisa ser dito para a comparação ser interpretável. API custa zero porque a execução é local, mas energia, memória e tempo não são gratuitos.

## Slide 14 - A nota nem sempre coincide com o texto

Mostrar dois casos reais. O primeiro é uma reclamação com expressão lexical positiva. A SVM e o MLP classificaram como positivo. No segundo, a avaliação elogia o produto e reclama da loja, apesar de nota 5, e o LLM previu negativo. Essas interpretações são hipóteses de análise de erro, não explicações causais garantidas.

## Slide 15 - Conclusões e limites do experimento

O MLP ficou em torno de 0,911 e a SVM de 0,910 no F1 macro. O intervalo da diferença inclui zero. O LLM ficou próximo, com AUC alta e latência maior. Não existe evidência de que profundidade ou mais exemplos sempre melhorem. Limitações: uma plataforma de 2018, 5 mil textos, uma semente, notas indiretas e possível presença de dados no pré-treino do LLM.

## Slide 16 - Reprodução e próximos passos

Apresentar a organização do código, relatório, prompts, métricas e respostas brutas. Demonstrar a classificação de textos novos no terminal. Próximos passos: repetir sementes e exemplos, testar dados recentes, divisão por tempo ou grupos, classe neutra e modelos maiores.

## Demonstração de um minuto

Abra um terminal na pasta RNA e execute:

```powershell
.\.venv\Scripts\python.exe run.py predict --text "O produto veio quebrado e não funciona."
.\.venv\Scripts\python.exe run.py predict --text "Adorei o produto, funciona muito bem!"
```

Explique que esses exemplos ilustram a aplicação. A avaliação quantitativa vem do teste fixo de 500 textos. A demonstração não utiliza API nem precisa de internet.

## Perguntas de defesa

**Por que esse tema é deep learning?** O MLP possui três camadas ocultas e aprende transformações sucessivas por retropropagação. O Qwen também é uma rede profunda, usada aqui sem alterar os pesos.

**Por que o MLP não superou claramente a SVM?** Texto com TF-IDF pode ser bem separado por uma fronteira linear. Profundidade adiciona capacidade, mas não garante ganho. A diferença observada tem intervalo incluindo zero.

**Por que excluir nota 3?** Para estudar primeiro um problema binário. Isso simplifica a tarefa e limita as conclusões. Uma extensão inclui a classe neutra.

**Por que não usar só acurácia?** Há mais avaliações positivas. F1 macro dá o mesmo peso às duas classes.

**Como calcular AUC do LLM?** Usamos os scores contínuos dos tokens 0 e 1, normalizados entre os dois rótulos. Não pedimos que o modelo invente sua confiança.

**Mais exemplos sempre ajudam?** Não. A condição de 20-shot teve queda de F1 neste experimento. A lista de exemplos e o modelo pequeno influenciam o resultado.

**Existe vazamento?** Não há textos idênticos entre partições, o TF-IDF é ajustado no treino e os exemplos de prompting são do treino. Não controlamos utilizadores e produtos entre partições, nem possível exposição da base no pré-treino do LLM.

**O custo foi zero?** O custo de API foi zero. O computador ainda consumiu tempo, energia e memória.

**Qual o próximo experimento?** Repetir com novas sementes, listas de exemplos e dados recentes, usando uma validação para selecionar prompts e um novo teste final.
