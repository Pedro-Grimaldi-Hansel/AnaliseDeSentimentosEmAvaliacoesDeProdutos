"""Gera relatorio PDF e fonte Markdown a partir dos resultados executados."""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                               SimpleDocTemplate, Spacer, Table, TableStyle)

from .analysis import DISPLAY
from .common import ROOT, config, read_json, write_json


def fmt(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def integer(value):
    return f"{value:,}".replace(",", ".")


def report_sections():
    settings = config()
    stats = read_json(ROOT / "results/data_summary.json")
    selection = read_json(ROOT / "results/model_selection.json")
    results = read_json(ROOT / "results/comparison.json")
    manifest = read_json(ROOT / "assets_manifest.json")
    paired = read_json(ROOT / "results/paired_comparisons.json")
    delta = read_json(ROOT / "results/mlp_vs_svm.json")
    examples = read_json(ROOT / "results/dataset_examples.json")
    errors = read_json(ROOT / "results/error_examples.json")
    runtime = read_json(ROOT / "results/llm_runtime.json")
    by_name = {r["model"]: r for r in results}
    best = max(results, key=lambda x: x["f1_macro"])
    llm_best = max(results[2:], key=lambda x: x["f1_macro"])
    svm, mlp = by_name["svm"], by_name["mlp"]
    # Cada secao tem pagina propria para leitura e apresentacao academica.
    pages = []
    def page(title, blocks):
        pages.append({"title": title, "blocks": blocks})
    page("Análise de sentimentos em avaliações de produtos", [
        ("subtitle", "Comparação entre SVM, MLP profundo e Qwen com zero-shot e few-shot"),
        ("p", "Relatório técnico da disciplina de Redes Neurais Artificiais. Experimento executado em 26 de novembro de 2026, com dados em português do B2W-Reviews01."),
        ("h", "Resumo"),
        ("p", f"Este trabalho investiga se uma rede neural profunda ou um modelo de linguagem oferece vantagem sobre uma SVM na classificação de avaliações de compras. A partir de {integer(stats['raw_rows'])} registros reais, a limpeza produziu {integer(stats['eligible_rows'])} textos elegíveis. Uma amostra estratificada de 5.000 avaliações foi dividida em 4.000 para treino, 500 para validação e 500 para teste. Todos os modelos receberam os mesmos textos de teste, com o mesmo corte de 600 caracteres."),
        ("p", f"A SVM obteve F1 macro de {fmt(svm['f1_macro'])} e o MLP de {fmt(mlp['f1_macro'])}. Entre as cinco configurações do Qwen, o maior F1 observado no teste foi {fmt(llm_best['f1_macro'])}, empatado em 5-shot e 10-shot. A maior pontuação global observada foi {DISPLAY[best['model']]}, com {fmt(best['f1_macro'])}. Esses valores descrevem este teste, sem estabelecer superioridade universal."),
        ("p", "O estudo inclui acurácia, precisão, revocação, F1, AUC-ROC, matrizes de confusão, intervalos bootstrap, latência e custo de API. As inferências do LLM foram locais. Os resultados e as respostas brutas estão salvos para conferência."),
        ("h", "Objetivo e hipótese"),
        ("p", "A pergunta experimental é se os ganhos de qualidade do deep learning ou do prompting justificam o custo de inferência em relação a uma abordagem linear. A hipótese de trabalho é que poucos exemplos podem ajudar o LLM, mas o ganho depende da seleção de exemplos e do modelo. O experimento permite observar tanto ganhos como perdas."),
        ("h", "Escopo da entrega"),
        ("p", "O projeto contém obtenção de dados, limpeza, balanceamento no treino, seleção de hiperparâmetros, treinamento, sete avaliações no mesmo teste, análise de erros, código de inferência, testes automatizados, documentação passo a passo e apresentação. Não há fine-tuning do Qwen."),
    ])
    dataset_blocks = [
        ("p", "A tarefa é classificação binária supervisionada. Cada amostra contém o texto de uma avaliação de compra e uma nota de 1 a 5. O rótulo desejado é 0 para negativo quando a nota é 1 ou 2, e 1 para positivo quando a nota é 4 ou 5. As notas 3 são excluídas para reduzir a ambiguidade nesta primeira versão."),
        ("p", "O B2W-Reviews01 reúne avaliações da Americanas coletadas de janeiro a maio de 2018. A base original possui 14 colunas. Este experimento utiliza somente review_text como atributo de entrada e overall_rating para criar o alvo. Os demais atributos, inclusive recommend_to_a_friend e dados do avaliador, não são entradas dos modelos."),
        ("table", [["Campo", "Papel no experimento"], ["review_text", "Texto de entrada, após limpeza e corte"],
                   ["overall_rating", "Apenas geração do rótulo desejado"], ["label", "Alvo binário: 0 negativo, 1 positivo"],
                   ["sample_id / text_hash", "Rastreabilidade e controle de duplicatas"]]),
        ("h", "Três exemplos reais do conjunto de treino"),
    ]
    for example in examples:
        dataset_blocks.append(("p", f"{example['sample_id']} - nota {example['overall_rating']} - alvo {'positivo (1)' if example['label'] else 'negativo (0)'}. Texto: “{example['text']}”"))
    dataset_blocks.append(("p", "Os exemplos mostram a entrada efetivamente usada pelo projeto, já normalizada. O texto de 600 caracteres pode terminar antes da avaliação original. A nota é uma aproximação do sentimento, e pode discordar do conteúdo textual."))
    page("Problema e conjunto de dados", dataset_blocks)
    page("Preparação dos dados e prevenção de vazamento", [
        ("p", "O pipeline decodifica entidades HTML, normaliza Unicode, remove marcações HTML e espaços repetidos, substitui URLs e e-mails e converte o texto para minúsculas. Acentos e negações são preservados. Não se removem stopwords: palavras como não podem mudar o sentimento."),
        ("table", [["Etapa", "Registros"], ["Base original", str(stats["raw_rows"])],
                   ["Textos vazios removidos", str(stats["empty_text_rows"])],
                   ["Notas neutras ou inválidas removidas após vazios", str(stats["neutral_or_invalid_rating_rows"])],
                   ["Linhas de textos com rótulos conflitantes removidas", str(stats["conflicting_rows_removed"])],
                   ["Duplicatas restantes removidas", str(stats["duplicate_rows_removed"])],
                   ["Avaliações elegíveis", str(stats["eligible_rows"])], ["Amostra estratificada", "5000"]]),
        ("p", "O hash considera exatamente o texto de entrada após o corte em 600 caracteres. Grupos de textos idênticos com rótulos opostos são excluídos por uma regra fixa antes da amostragem. A limpeza global torna a definição do benchmark dependente dessa regra, mas não ajusta modelos ou vocabulário ao teste."),
        ("table", [["Conjunto", "Negativo", "Positivo", "Total"], *[[name, str(stats[key]["class_counts"]["0"]), str(stats[key]["class_counts"]["1"]), str(stats[key]["rows"])] for name, key in (("Treino", "train"), ("Validação", "validation"), ("Teste", "test"))]]),
        ("figure", "class_distribution.png", 175),
        ("p", f"Semente fixa: {settings['seed']}. A SVM usa pesos inversos à frequência das classes. O MLP usa sobreamostragem aleatória somente do treino: {selection['mlp_balanced_class_counts']['0']} exemplos de cada classe, total {selection['mlp_balanced_train_size']}. Validação e teste mantêm a distribuição natural. O TF-IDF é ajustado somente no treino."),
    ])
    page("Modelos supervisionados e deep learning", [
        ("h", "Representação comum"),
        ("p", "O TF-IDF transforma os textos em vetores de 6.000 atributos usando unigramas e bigramas, frequência mínima de dois documentos, frequência de termo sublinear e normalização L2. A representação pode capturar expressões como não gostei. A ordem além dos bigramas se perde. O mesmo vocabulário atende à SVM e ao MLP."),
        ("h", "SVM linear"),
        ("p", f"A LinearSVC aprende um hiperplano que separa as classes. Avaliamos C em {{0,1; 1; 10}}, com class_weight=balanced. O maior F1 macro de validação selecionou C={selection['selected_svm_C']:g}. O score da função de decisão alimenta a AUC-ROC, sem interpretá-lo como probabilidade calibrada."),
        ("h", "MLP profundo"),
        ("p", f"A arquitetura é 6.000 entradas, camadas ocultas de 128, 64 e 32 neurônios com ReLU e uma saída sigmoide. São {integer(selection['mlp_parameters'])} parâmetros treináveis. Cada camada calcula uma transformação afim seguida de ativação. A retropropagação atualiza os pesos com Adam, taxa 0,001, lotes de 128 e entropia cruzada binária."),
        ("p", f"Testamos regularização L2 alpha em {{0,0001; 0,001}}, até 50 épocas, com parada após sete épocas sem melhorar o F1 macro de validação. O melhor checkpoint usa alpha={fmt(selection['selected_mlp_alpha'], 4)} e época {selection['selected_mlp_epoch']}. Essa rede tem três camadas ocultas e constitui a componente de deep learning do projeto. A implementação usa scikit-learn e CPU, sem dropout."),
        ("figure", "mlp_learning.png", 185),
        ("p", "As curvas permitem observar redução da perda de treino e eventual piora na validação. Guardamos o melhor checkpoint pela validação, e não o último estado treinado. O teste só é usado após encerrar a seleção dos modelos supervisionados."),
    ])
    from .llm import SYSTEM_PROMPT
    page("LLM e desenho do prompting", [
        ("p", f"O modelo é {settings['llm_model_id']}, com cerca de 0,5 bilhão de parâmetros, quantizado em Q4_K_M. A execução usa llama.cpp {manifest['llama_cpp_version']}, CPU com oito threads e contexto de 4.096 tokens. Os pesos permanecem congelados. Este modelo pequeno viabiliza a execução local, mas não representa todos os LLMs disponíveis."),
        ("h", "Instrução fixa usada em todos os prompts"),
        ("p", SYSTEM_PROMPT),
        ("table", [["Condição", "Exemplos negativos", "Exemplos positivos"], ["Zero-shot", "0", "0"],
                   ["3-shot", "2", "1"], ["5-shot", "3", "2"], ["10-shot", "5", "5"], ["20-shot", "10", "10"]]),
        ("p", "A seleção determinística sorteia textos completos de 30 a 180 caracteres somente do treino e alterna classes, começando pela negativa. As condições usam prefixos da mesma lista de 20 exemplos. Há um pequeno desbalanceamento inevitável nos números ímpares de exemplos. Os textos de teste permanecem idênticos aos da Etapa I. Prompts completos e IDs dos exemplos estão em prompts/."),
        ("h", "Score contínuo para calcular AUC-ROC"),
        ("p", "Os rótulos 0 e 1 são tokens únicos, conferidos no início. A geração tem temperatura zero e gramática que permite apenas esses rótulos. Recuperamos os logaritmos das probabilidades e calculamos s = exp(l1) / [exp(l0) + exp(l1)]. Um bias idêntico de +20 em ambos garante sua presença no retorno e cancela nessa razão. A classe prevista corresponde a s maior ou igual a 0,5."),
        ("p", "O score é uma probabilidade condicional entre os dois rótulos, não uma confiança verbal inventada pelo modelo. Não afirmamos calibração. Salvamos respostas brutas, tempos, scores e hashes dos prompts. Não houve ajuste do prompt a partir dos resultados do teste."),
    ])
    page("Métricas e resultados globais", [
        ("p", "Acurácia mede a proporção de acertos. Precisão positiva mede quantas previsões positivas estão corretas, e revocação positiva mede quantos positivos reais são recuperados. O F1 combina precisão e revocação. O F1 macro calcula a média simples das duas classes e é a medida principal, pois cerca de 71% das avaliações do teste são positivas. AUC-ROC usa scores contínuos."),
        ("table", [["Modelo", "Acur.", "Prec.+", "Rev.+", "F1+", "F1 macro", "AUC"],
                   *[[DISPLAY[r["model"]], *[fmt(r[k]) for k in ("accuracy", "precision_positive", "recall_positive", "f1_positive", "f1_macro", "auc_roc")]] for r in results]]),
        ("figure", "f1_comparison.png", 220),
        ("p", "As barras de incerteza usam 1.000 reamostragens bootstrap das 500 avaliações do teste, com intervalo percentil de 95%. Esses intervalos descrevem a variação da amostra de teste com modelos fixos, sem medir variação entre sementes de treinamento ou listas de exemplos."),
        ("p", "Os relatórios completos por classe, o F1 ponderado e a precisão média também estão em results/metrics/. Uma estratégia que sempre prevê positivo teria acurácia 0,706, o que ilustra por que a acurácia isolada não basta."),
    ])
    page("Curvas ROC e matrizes de confusão", [
        ("figure", "roc_curves.png", 275),
        ("p", "A ROC compara a taxa de verdadeiros positivos com a taxa de falsos positivos ao variar o limiar. Uma AUC elevada pode coexistir com F1 menor no limiar fixado. Por isso, o experimento apresenta ambos e não ajusta limiares pelo teste."),
        ("figure", "confusion_matrices.png", 270),
        ("p", "Em todas as matrizes, linhas representam os rótulos reais e colunas as previsões. A ordem é negativo, positivo. Há 147 negativos e 353 positivos em cada avaliação. Os erros fora da diagonal permitem separar reclamações classificadas como elogios de elogios classificados como reclamações."),
    ])
    class_rows = [["Modelo", "Prec. neg.", "Rev. neg.", "F1 neg.", "F1 pos."]]
    for r in results:
        negative = r["classification_report"]["negativo"]
        class_rows.append([DISPLAY[r["model"]], fmt(negative["precision"]), fmt(negative["recall"]), fmt(r["f1_negative"]), fmt(r["f1_positive"])])
    page("Comparação crítica dos resultados", [
        ("table", class_rows),
        ("p", f"A diferença de F1 macro entre MLP e SVM foi {fmt(delta['delta_f1_macro'], 4)}, com intervalo bootstrap pareado de 95% [{fmt(delta['ci95'][0], 4)}; {fmt(delta['ci95'][1], 4)}]. O pareamento usa as mesmas avaliações em cada reamostragem. Se o intervalo inclui zero, os dados não sustentam uma diferença clara entre os dois modelos neste teste."),
        ("table", [["LLM contra " + DISPLAY[paired[0]["reference"]], "Diferença F1 macro", "IC 95% pareado"],
                   *[[DISPLAY[r["llm"]], fmt(r["delta_f1_macro"], 4), f"[{fmt(r['ci95'][0], 4)}; {fmt(r['ci95'][1], 4)}]"] for r in paired]]),
        ("p", "A SVM tem treinamento e inferência baratos, mas depende da representação lexical. O MLP aprende combinações não lineares dos mesmos atributos e permite estudar profundidade, retropropagação e overfitting. O LLM usa conhecimento de pré-treino e instruções, dispensando treinamento local supervisionado de seus pesos, mas introduz maior latência e sensibilidade aos exemplos."),
        ("p", "O maior F1 entre as condições do LLM ocorreu em 5-shot e 10-shot, com empate. Essa observação não transforma essas condições em escolhas validadas para novos dados: escolher o vencedor pelo teste é uma análise descritiva. Para uma decisão de implantação seria necessário selecionar o prompt e o número de exemplos na validação e usar outro teste final."),
        ("p", "As cinco comparações compartilham dados e exemplos, e não aplicamos correção de múltiplas comparações. Os intervalos são exploratórios. Não supomos que mais exemplos produzam melhoria monotônica, nem que três camadas ocultas necessariamente superem uma SVM."),
    ])
    page("Tempo de inferência e custo", [
        ("table", [["Modelo", "Segundos por 100", "Custo de API USD"],
                   *[[DISPLAY[r["model"]], fmt(r["seconds_per_100"], 4), "0,00"] for r in results]]),
        ("figure", "latency.png", 205),
        ("p", f"O carregamento do servidor e do modelo levou {fmt(runtime['startup_seconds'], 2)} segundos e aparece separado da inferência. SVM e MLP usam a mediana de cinco lotes após aquecimento, incluindo TF-IDF. No LLM, o tempo soma as latências HTTP locais de cada amostra, com cache de prefixo ativo e aquecimento em um texto de treino."),
        ("p", "O cache reutiliza o prefixo fixo de instruções e exemplos. Isso corresponde a um cenário de várias classificações com o mesmo prompt e evita reprocessar todos os exemplos a cada consulta. Os resultados não representam a latência de uma consulta isolada com cache vazio. Os protocolos diferem entre lotes supervisionados e requisições sequenciais do LLM, e essa diferença deve ser considerada."),
        ("p", "O custo monetário de API é zero porque não usamos API externa. Isso não significa custo computacional zero: há consumo de energia, memória, armazenamento e tempo. Não estimamos energia sem medição. Os tempos dependem do hardware e da carga do computador. Treinamento, seleção e inferência aparecem separadamente nos JSONs."),
    ])
    error_blocks = [("p", "As notas fornecem supervisão indireta. Uma divergência pode indicar erro do modelo, opinião mista ou incompatibilidade entre a nota e o texto. Os casos abaixo são erros reais e foram escolhidos para inspeção, sem modificar o treinamento ou os prompts.")]
    for name in ("svm", "mlp", llm_best["model"]):
        error = next(e for e in errors if e["model"] == name)
        error_blocks.append(("h", DISPLAY[name] + " - " + error["sample_id"]))
        error_blocks.append(("p", f"Nota {error['rating']}. Alvo {'positivo' if error['label'] else 'negativo'}, previsão {'positivo' if error['prediction'] else 'negativo'}. Texto: “{error['text']}”"))
    error_blocks.extend([
        ("h", "Como interpretar os erros"),
        ("p", "Inspecionar negações e contrastes, referências à entrega, expectativas sobre qualidade e situações em que o texto contém elogio mas a nota é baixa. A expressão correta em português nem sempre corresponde à polaridade que um modelo lexical aprende. Essa inspeção sugere hipóteses, sem provar causas individuais das decisões."),
        ("p", "O arquivo results/error_examples.json guarda três exemplos por modelo e results/all_predictions.csv permite comparar todas as decisões por amostra. Uma auditoria humana das notas seria necessária para separar sistematicamente erros de anotação de erros dos classificadores."),
    ])
    page("Análise de erros em avaliações reais", error_blocks)
    page("Conclusões limites e próximos passos", [
        ("h", "O que funcionou"),
        ("p", f"O pipeline reproduz uma tarefa de classificação em português com dois modelos supervisionados e cinco condições de prompting. SVM e MLP atingiram F1 macro de {fmt(svm['f1_macro'])} e {fmt(mlp['f1_macro'])}. O maior valor observado entre todas as condições foi {fmt(best['f1_macro'])}, em {DISPLAY[best['model']]}. A comparação deve considerar os intervalos e o custo de inferência, além da pontuação pontual."),
        ("h", "Limites do estudo"),
        ("p", "A amostra contém 5.000 avaliações de uma única plataforma e período de 2018. Não há validação temporal, por novo utilizador ou por novo produto. As partições evitam textos idênticos, mas utilizadores e produtos podem reaparecer, e textos quase duplicados podem permanecer. Os resultados não demonstram generalização para outros domínios."),
        ("p", "A nota é um rótulo indireto e a classe neutra foi removida. O corte de 600 caracteres pode eliminar informação. Há apenas uma semente e uma lista de exemplos. O Qwen de 0,5B quantizado tem capacidade e competência linguística limitadas. Modelos comerciais maiores podem comportar-se de outra forma."),
        ("p", "Não sabemos se a base pública apareceu no pré-treino do LLM. O experimento compara sistemas, e não igualdade de dados de treinamento: o LLM já teve acesso a um grande pré-treino, enquanto SVM e MLP recebem 4.000 textos rotulados locais. Os scores não foram calibrados."),
        ("h", "Próximos passos"),
        ("p", "Repetir o estudo com várias sementes e listas de exemplos, aumentar o teste, usar divisão temporal ou por grupos e incluir a classe neutra. Selecionar prompts e limiares somente na validação. Avaliar um encoder pré-treinado em português e um LLM maior, medir energia e usar dados recentes coletados após o treinamento do LLM."),
        ("h", "Decisão prática"),
        ("p", "Neste escopo, um classificador supervisionado compacto é um ponto de partida forte quando já existem rótulos. O LLM local oferece uma alternativa por instrução com custo de inferência maior. A adoção depende de qual erro é mais prejudicial, da disponibilidade de rótulos e dos limites de latência."),
    ])
    page("Reprodução e referências", [
        ("p", "O diretório raiz contém config.json, run.py e os scripts PowerShell. A execução completa é .\\executar.ps1. Para reinstalar dependências e baixar os arquivos públicos, use .\\preparar_ambiente.ps1. As respostas do LLM são persistidas por amostra e retomadas com conferência de fingerprint. A regeneração de relatório e gráficos usa os resultados salvos e não repete inferências."),
        ("table", [["Evidência", "Local"], ["Origem, revisão e SHA256", "assets_manifest.json"],
                   ["Divisão e contagem dos dados", "results/data_summary.json"],
                   ["Hiperparâmetros e épocas", "results/model_selection.json"],
                   ["Prompts e exemplos", "prompts/"], ["Métricas e respostas originais", "results/metrics/ e results/llm_raw/"],
                   ["Previsões pareadas", "results/all_predictions.csv"], ["Testes de metodologia", "tests/test_methodology.py"],
                   ["Conferência do enunciado", "results/requirements_audit.json"]]),
        ("h", "Referências e fontes primárias"),
        ("p", "B2W Digital. B2W-Reviews01. Base pública e README. https://github.com/americanas-tech/b2w-reviews01. Licença CC BY-NC-SA 4.0, uso acadêmico não comercial com atribuição."),
        ("p", "Scikit-learn. Documentação de TF-IDF, LinearSVC, MLPClassifier e métricas. https://scikit-learn.org/stable/. Versão usada: 1.7.2."),
        ("p", "Qwen Team. Qwen2.5-0.5B-Instruct-GGUF. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF. Licença Apache 2.0. Revisão e SHA256 registrados no manifesto."),
        ("p", f"ggml-org. llama.cpp, versão {manifest['llama_cpp_version']}. https://github.com/ggml-org/llama.cpp. Documentação da API local: tools/server/README.md."),
        ("p", "Enunciado da disciplina. Trabalho de Implementação de Redes Neurais Artificiais, duas páginas, fornecido pelo aluno. Cópia em docs/enunciado.pdf. Equipe de até três integrantes, relatório técnico e apresentação remota. O enunciado informa apresentações em 02 e 04/12."),
        ("p", "Acesso às fontes e execução: 26/11/2026. O guia passo a passo documenta a execução do experimento e a interpretação das métricas."),
    ])
    return pages


def generate_report():
    destination = ROOT / "docs"
    destination.mkdir(exist_ok=True)
    pages = report_sections()
    write_json(ROOT / "results/report_content.json", pages)
    markdown = []
    for page in pages:
        markdown.append("# " + page["title"])
        for block in page["blocks"]:
            kind = block[0]
            if kind == "table":
                rows = block[1]
                markdown.append("\n".join(["| " + " | ".join(str(v).replace("|", "/") for v in rows[0]) + " |",
                                             "| " + " | ".join("---" for _ in rows[0]) + " |",
                                             *["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in rows[1:]]]))
            elif kind == "figure":
                markdown.append(f"![{Path(block[1]).stem}](../results/figures/{block[1]})")
            else:
                markdown.append(("## " if kind == "h" else "") + block[1])
        markdown.append("\n---\n")
    (destination / "relatorio_tecnico.md").write_text("\n\n".join(markdown), "utf-8")
    fonts_dir = Path("C:/Windows/Fonts")
    if (fonts_dir / "arial.ttf").exists():
        pdfmetrics.registerFont(TTFont("RNA", str(fonts_dir / "arial.ttf")))
        pdfmetrics.registerFont(TTFont("RNA-Bold", str(fonts_dir / "arialbd.ttf")))
    else:
        from matplotlib import font_manager
        pdfmetrics.registerFont(TTFont("RNA", font_manager.findfont("DejaVu Sans")))
        pdfmetrics.registerFont(TTFont("RNA-Bold", font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))))
    styles = {
        "title": ParagraphStyle("RNA-title", fontName="RNA-Bold", fontSize=20, leading=25, spaceAfter=17, textColor=colors.black),
        "subtitle": ParagraphStyle("RNA-subtitle", fontName="RNA", fontSize=13, leading=18, spaceAfter=15, textColor=colors.black),
        "p": ParagraphStyle("RNA-p", fontName="RNA", fontSize=10.3, leading=14.1, spaceAfter=9, textColor=colors.HexColor("#17212E")),
        "h": ParagraphStyle("RNA-h", fontName="RNA-Bold", fontSize=12.1, leading=16, spaceBefore=7, spaceAfter=7, keepWithNext=True, textColor=colors.black),
        "cell": ParagraphStyle("RNA-cell", fontName="RNA", fontSize=8.4, leading=11.4, textColor=colors.black),
        "header": ParagraphStyle("RNA-header", fontName="RNA-Bold", fontSize=8.5, leading=11.4, textColor=colors.white),
    }
    width = A4[0] - 96
    flow = []
    escape = lambda value: html.escape(str(value))
    for index, page in enumerate(pages):
        if index:
            flow.append(PageBreak())
        flow.append(Paragraph(escape(page["title"]), styles["title"]))
        for block in page["blocks"]:
            kind = block[0]
            if kind in ("p", "h", "subtitle"):
                flow.append(Paragraph(escape(block[1]), styles[kind]))
            elif kind == "figure":
                image_path = ROOT / "results/figures" / block[1]
                iw, ih = ImageReader(str(image_path)).getSize()
                height = min(block[2], width * ih / iw)
                image = Image(str(image_path), width=height * iw / ih, height=height)
                image.hAlign = "CENTER"
                flow.extend([Spacer(1, 4), image, Spacer(1, 9)])
            elif kind == "table":
                rows = block[1]
                ncols = len(rows[0])
                if ncols == 7:
                    widths = [105] + [(width - 105) / 6] * 6
                elif ncols == 2:
                    widths = [width * 0.49, width * 0.51]
                elif ncols == 3:
                    widths = [width * 0.46, width * 0.27, width * 0.27]
                else:
                    widths = [width * 0.30] + [width * 0.70 / (ncols - 1)] * (ncols - 1)
                table = Table([[Paragraph(escape(v), styles["header" if i == 0 else "cell"]) for v in row] for i, row in enumerate(rows)], colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183D55")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F0F4F7")]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D9D9D9")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ]))
                flow.extend([Spacer(1, 3), table, Spacer(1, 10)])
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("RNA", 8)
        canvas.setFillColor(colors.HexColor("#536275"))
        canvas.drawString(48, 25, "Redes Neurais Artificiais - B2W-Reviews01 - 26/11/2026")
        canvas.drawRightString(A4[0] - 48, 25, str(doc.page))
        canvas.restoreState()
    document = SimpleDocTemplate(str(destination / "relatorio_tecnico.pdf"), pagesize=A4,
                rightMargin=48, leftMargin=48, topMargin=44, bottomMargin=43,
                title="Análise de sentimentos em avaliações de produtos", author="Projeto da disciplina de Redes Neurais Artificiais")
    document.build(flow, onFirstPage=footer, onLaterPages=footer)
    print("Relatorio PDF e Markdown gerados em docs/", flush=True)
