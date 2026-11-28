# Análise de sentimentos em português

Projeto da disciplina de Redes Neurais Artificiais baseado no B2W-Reviews01. Compara **SVM linear**, **MLP profundo** e **Qwen2.5-0.5B-Instruct** com zero-shot e few-shot de **3, 5, 10 e 20 exemplos**.

O experimento foi executado com dados reais. As tabelas e os gráficos são calculados das previsões salvas, sem simulação de resultados. São 4.000 exemplos de treino, 500 de validação e as mesmas 500 avaliações de teste para os sete sistemas.

## Comece por aqui

- `docs/guia_passo_a_passo.md`: explicação completa, desde os dados até a interpretação dos resultados.
- `docs/relatorio_tecnico.pdf`: relatório técnico para leitura e revisão.
- `docs/relatorio_tecnico.md`: versão editável do conteúdo do relatório.
- `docs/apresentacao.pptx`: apresentação editável com notas do apresentador.
- `docs/apresentacao.pdf`: cópia da apresentação para uso remoto.
- `docs/roteiro_apresentacao.md`: fala sugerida, demonstração e perguntas de defesa.
- `docs/conferencia_enunciado.md`: requisitos do PDF e onde cada um foi atendido.
- `results/comparison.csv`: resultados numéricos dos sete sistemas.

## Execução no Windows

Abra um PowerShell na pasta `RNA/analiseDeSentimentosEmAvaliacoesDeProdutos`. Todos os comandos deste guia partem dessa pasta. O ambiente `.venv` já está preparado neste computador.

```powershell
# Demonstração rápida, sem treinar novamente
.\executar.ps1 -Etapa predict -Texto "O produto chegou com defeito e não funciona."

# Conferir os testes
.\executar.ps1 -Etapa test

# Auditoria dos resultados já existentes
.\executar.ps1 -Etapa audit
```

Se a política do PowerShell impedir scripts, use os comandos Python equivalentes, sem precisar alterar a configuração do sistema:

```powershell
.\.venv\Scripts\python.exe run.py predict --text "Adorei o produto!"
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe run.py audit
```

## Reproduzir o experimento

```powershell
# Em outro computador: Python 3.12 instalado, internet e cerca de 2 GB livres
.\preparar_ambiente.ps1

# Reexecutar dados, modelos, LLM, análise, relatório e auditoria
.\executar.ps1
```

As respostas existentes do LLM são reutilizadas somente quando o fingerprint do experimento coincide. Isso preserva os tempos originalmente medidos. Para uma nova medição completa, mova `results/llm_raw/` para uma pasta de backup antes de executar a etapa `llm`. Alterações na configuração exigem repetir as etapas dependentes e guardar os resultados anteriores separadamente. Não misture resultados de configurações diferentes.

Também é possível executar uma etapa por vez:

```powershell
.\executar.ps1 -Etapa prepare
.\executar.ps1 -Etapa train
.\executar.ps1 -Etapa llm
.\executar.ps1 -Etapa analyze
.\executar.ps1 -Etapa report
.\executar.ps1 -Etapa audit
```

O servidor do LLM abre somente em `127.0.0.1`, numa porta temporária, e encerra ao concluir. A inferência não envia avaliações para serviços externos. O download inicial dos componentes públicos requer internet. Não há chave de API ou cobrança de API.

## Estrutura

```text
analiseDeSentimentosEmAvaliacoesDeProdutos/
  config.json                 configuração e semente do experimento
  run.py                      entrada principal
  executar.ps1                atalho para as etapas
  preparar_ambiente.ps1        instalação e download
  requirements.txt            dependências Python
  assets_manifest.json        origem, revisão e SHA256 dos arquivos
  src/sentimentos/             implementação dos experimentos
  scripts/                    download dos dados e demonstração
  tests/                      testes de metodologia
  data/raw/                   CSV original e README da fonte
  data/processed/             treino, validação e teste
  models/classifiers/         pipelines SVM e MLP treinados
  models/llm/                 pesos Qwen quantizados
  tools/llama/                executáveis oficiais llama.cpp
  prompts/                    instrução, exemplos e cinco prompts
  results/                    métricas, previsões, respostas e gráficos
  docs/                       relatório, guia e apresentação
```

## Decisões principais

Notas 1 e 2 geram o alvo negativo, notas 4 e 5 o positivo. A nota 3 fica fora deste estudo binário. Somente o texto entra nos modelos. A limpeza mantém acentos e negações, corta todos os textos em 600 caracteres e elimina duplicatas e rótulos conflitantes antes da divisão. O vocabulário TF-IDF é ajustado exclusivamente no treino.

A SVM usa pesos por classe. O MLP tem camadas `6000 → 128 → 64 → 32 → 1`, ReLU, saída sigmoide, Adam, regularização L2 e sobreamostragem somente no treino. A validação escolhe hiperparâmetros e checkpoint. O teste fica reservado à avaliação final.

O Qwen usa pesos congelados e exemplos apenas do treino. AUC-ROC é calculada a partir de scores contínuos dos tokens `0` e `1`, não de uma confiança verbal. As probabilidades não são tratadas como calibradas.

## Recursos e limitações

O projeto usa CPU. O arquivo do Qwen ocupa aproximadamente 491 MB e a base original 49 MB. A inferência de 2.500 casos foi concluída neste computador. O tempo em outra máquina depende do processador e da carga em uso. O espaço total com ambiente, ferramentas, modelos e saídas pode superar 1 GB.

O custo de API é zero, mas tempo de CPU, energia e armazenamento continuam existindo. O experimento usa uma amostra, uma semente, uma lista de exemplos e um LLM pequeno. As conclusões não se estendem automaticamente a modelos maiores ou a dados recentes.

## Atualização dos slides

O PowerPoint e o PDF prontos estão em `docs/`. O PowerPoint pode ser editado diretamente no PowerPoint ou LibreOffice. `run.py all` regenera o experimento, os gráficos e o relatório; a geração de slides é opcional e ocorre somente quando o exportador local está disponível.

Os auxiliares `build_slides.mjs`, `export_slide_pdf.py`, `runtime_paths*.json` e `gerar_apresentacao.ps1` dependem de um ambiente local de exportação de apresentações e ficam fora do versionamento. Neste computador, continuam disponíveis para regenerar os slides com `gerar_apresentacao.ps1`. Uma cópia obtida pelo Git não precisa dessas ferramentas para executar o experimento.

## Arquivos versionados

O `.gitignore` exclui ambientes virtuais, caches, dados baixados e processados, pesos dos modelos, executáveis, respostas brutas do LLM, logs, temporários, configurações locais e auxiliares de geração dos slides. Esses arquivos permanecem disponíveis neste computador. Código, configuração do experimento, manifesto de origem, prompts, métricas, previsões, figuras, relatório e apresentação podem ser versionados. `scripts/bootstrap_assets.py` e `scripts/demo.py` fazem parte do projeto: o primeiro baixa os componentes necessários, e o segundo demonstra os classificadores treinados.

## Fontes e atribuição

- B2W Digital, [B2W-Reviews01](https://github.com/americanas-tech/b2w-reviews01), licença CC BY-NC-SA 4.0. Uso acadêmico não comercial. O README original acompanha os dados.
- Qwen Team, [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), licença Apache 2.0.
- ggml-org, [llama.cpp](https://github.com/ggml-org/llama.cpp), licença MIT e licenças de seus componentes.
- [Scikit-learn](https://scikit-learn.org/stable/) para modelos, representação e métricas.

As licenças de dados, modelos e ferramentas utilizadas estão indicadas nas respectivas fontes.
