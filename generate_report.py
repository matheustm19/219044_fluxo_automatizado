#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gera relatório de desempenho (Markdown), figuras e testes a partir de results.json.

Exemplo:
    python generate_report.py --input results.json --output relatorio_desempenho.md
Dependências: numpy, matplotlib, scipy.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

METRICS = {
    "r2": {"label": "R²", "higher_is_better": True, "unit": "adimensional"},
    "rmse": {"label": "RMSE", "higher_is_better": False, "unit": "unidade da UCS"},
    "mape_percent": {"label": "MAPE", "higher_is_better": False, "unit": "%"},
}
MODEL_LABELS = {
    "linear_regression": "Regressão linear",
    "knn_regressor": "KNN",
    "svr_rbf": "SVR (RBF)",
    "random_forest": "Random Forest",
}
COLORS = ["#2F5597", "#70AD47", "#ED7D31", "#8064A2"]


def resolve_input(path: Path) -> Path:
    if path.is_file():
        return path
    # Aceita o erro comum results.jason como alias de results.json.
    if path.name.lower() == "results.jason":
        corrected = path.with_name("results.json")
        if corrected.is_file():
            return corrected
    raise FileNotFoundError(f"Arquivo de entrada não encontrado: {path}")


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def fmt(value: float, digits: int = 4) -> str:
    return "—" if not np.isfinite(value) else f"{value:.{digits}f}"


def p_fmt(p: float) -> str:
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values, in original order."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate([(n - i) * p[order[i]] for i in range(n)])
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def extract_fold_data(data: dict, model_names: list[str]):
    run_lookup = {}
    for run in data["runs"]:
        run_lookup[(run["model"], int(run["seed"]))] = sorted(run["folds"], key=lambda f: int(f["fold"]))
    seeds = [int(s) for s in data["metadata"]["cv"]["seeds"]]
    expected = len(seeds) * int(data["metadata"]["cv"]["n_splits"])
    for model in model_names:
        if sum(len(run_lookup.get((model, seed), [])) for seed in seeds) != expected:
            raise ValueError(f"Dados incompletos para {model}; esperados {expected} folds.")
    return run_lookup, seeds


def flatten_metric(run_lookup, model: str, seeds: list[int], metric: str) -> np.ndarray:
    return np.asarray([
        float(fold["metrics"][metric])
        for seed in seeds
        for fold in run_lookup[(model, seed)]
    ], dtype=float)


def statistical_tests(run_lookup, model_names: list[str], seeds: list[int], n_splits: int):
    """Friedman exploratório e t pareado corrigido para CV repetida; Holm por métrica."""
    tests = {}
    for metric, spec in METRICS.items():
        matrix = np.column_stack([flatten_metric(run_lookup, m, seeds, metric) for m in model_names])
        # Friedman é apresentado como teste global exploratório: folds de CV não são independentes.
        try:
            friedman = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
            omnibus = {"statistic": float(friedman.statistic), "p_value": float(friedman.pvalue)}
        except ValueError:
            omnibus = {"statistic": None, "p_value": None}

        pair_rows = []
        raw_p = []
        for i, j in itertools.combinations(range(len(model_names)), 2):
            a, b = matrix[:, i], matrix[:, j]
            direction = 1.0 if spec["higher_is_better"] else -1.0
            diff = direction * (a - b)  # > 0 favorece o modelo A
            n = len(diff)
            var_diff = float(np.var(diff, ddof=1))
            if var_diff == 0:
                t_stat = 0.0 if float(np.mean(diff)) == 0 else math.copysign(float("inf"), float(np.mean(diff)))
                p_value = 1.0 if float(np.mean(diff)) == 0 else 0.0
            else:
                # Nadeau–Bengio: SE² = (1/N + n_teste/n_treino) * var(diferenças).
                # A razão média treino/teste é calculada a partir dos folds efetivos.
                test_train_ratios = []
                for seed in seeds:
                    for fold in run_lookup[(model_names[i], seed)]:
                        n_test = int(fold["metrics"]["n_samples"])
                        n_train = len(fold["train_indices"])
                        test_train_ratios.append(n_test / n_train)
                correction = (1.0 / n) + float(np.mean(test_train_ratios))
                se = math.sqrt(correction * var_diff)
                t_stat = float(np.mean(diff) / se)
                p_value = float(2 * stats.t.sf(abs(t_stat), df=n - 1))
            raw_p.append(p_value)
            pair_rows.append({
                "model_a": model_names[i], "model_b": model_names[j],
                "mean_difference_favoring_a": float(np.mean(diff)),
                "t_statistic": float(t_stat), "df": n - 1, "p_value": p_value,
            })
        adjusted = holm_adjust(raw_p)
        for row, p_adj in zip(pair_rows, adjusted):
            row["p_holm"] = p_adj
            row["significant_005"] = bool(p_adj < 0.05)
        tests[metric] = {"friedman_exploratory": omnibus, "pairwise_corrected_t": pair_rows}
    return tests


def composite_index(summary: dict, model_names: list[str]):
    """Equal-weight min–max index across candidate models; best metric = 100 directionally."""
    raw = {metric: np.asarray([
        float(summary[m][metric]["mean_across_all_25_folds"]) for m in model_names
    ]) for metric in METRICS}
    normalized = {m: {} for m in model_names}
    for metric, spec in METRICS.items():
        vals = raw[metric]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if np.isclose(hi, lo):
            scores = np.full(len(vals), 100.0)
        elif spec["higher_is_better"]:
            scores = 100.0 * (vals - lo) / (hi - lo)
        else:
            scores = 100.0 * (hi - vals) / (hi - lo)
        for model, score in zip(model_names, scores):
            normalized[model][metric] = float(score)
    result = {}
    for model in model_names:
        result[model] = {
            "components": normalized[model],
            "score": float(np.mean(list(normalized[model].values()))),
        }
    return result


def make_figures(data, model_names, run_lookup, seeds, summary, composite, figures_dir: Path):
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = [MODEL_LABELS.get(m, m) for m in model_names]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 12, "axes.labelsize": 10,
                         "figure.dpi": 120, "savefig.dpi": 300})

    # Distribuições das métricas por fold.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, (metric, spec) in zip(axes, METRICS.items()):
        values = [flatten_metric(run_lookup, m, seeds, metric) for m in model_names]
        bp = ax.boxplot(values, patch_artist=True, tick_labels=labels, showmeans=True,
                        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#333333", "markersize": 5})
        for box, color in zip(bp["boxes"], COLORS):
            box.set_facecolor(color); box.set_alpha(0.78)
        ax.set_title(f"{spec['label']} — {'maior é melhor' if spec['higher_is_better'] else 'menor é melhor'}")
        ax.set_ylabel(spec["unit"])
        ax.tick_params(axis="x", rotation=22)
        ax.grid(axis="y", alpha=0.22)
    fig.suptitle("Distribuição das métricas nos folds de validação cruzada", fontsize=15, fontweight="bold")
    fig.savefig(figures_dir / "distribuicao_metricas.png", bbox_inches="tight")
    plt.close(fig)

    # Observado versus previsto, agregando predições out-of-fold de todos os seeds.
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9), sharex=True, sharey=True, constrained_layout=True)
    axes = axes.ravel()
    all_values = []
    for model in model_names:
        for seed in seeds:
            for fold in run_lookup[(model, seed)]:
                all_values.extend(fold["y_true"]); all_values.extend(fold["y_pred"])
    low, high = min(all_values), max(all_values)
    pad = (high - low) * 0.04 if high > low else 1
    low, high = low - pad, high + pad
    for ax, model, color in zip(axes, model_names, COLORS):
        observed, predicted = [], []
        for seed in seeds:
            for fold in run_lookup[(model, seed)]:
                observed.extend(fold["y_true"]); predicted.extend(fold["y_pred"])
        ax.scatter(observed, predicted, s=14, alpha=0.20, color=color, edgecolors="none", rasterized=True)
        ax.plot([low, high], [low, high], linestyle="--", color="#555555", linewidth=1.3, label="Predição ideal")
        ax.set_title(MODEL_LABELS.get(model, model), fontweight="bold")
        ax.set_xlim(low, high); ax.set_ylim(low, high)
        ax.set_xlabel("UCS observada (MPa)"); ax.set_ylabel("UCS prevista (MPa)")
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Valores observados versus predições out-of-fold", fontsize=15, fontweight="bold")
    fig.savefig(figures_dir / "observado_vs_previsto.png", bbox_inches="tight")
    plt.close(fig)

    # Índice composto com decomposição.
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ordered = sorted(model_names, key=lambda m: composite[m]["score"], reverse=True)
    vals = [composite[m]["score"] for m in ordered]
    bars = ax.bar([MODEL_LABELS.get(m, m) for m in ordered], vals,
                  color=[COLORS[model_names.index(m)] for m in ordered], alpha=0.86)
    for bar, value in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, value + 1, f"{value:.1f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(110, max(vals) + 12))
    ax.set_ylabel("Índice composto relativo (0–100)")
    ax.set_title("Desempenho composto — pesos iguais para R², RMSE e MAPE", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(figures_dir / "indice_composto.png", bbox_inches="tight")
    plt.close(fig)
    return [figures_dir / "distribuicao_metricas.png", figures_dir / "observado_vs_previsto.png", figures_dir / "indice_composto.png"]


def generate_report(data, input_path: Path, output_path: Path, figures_dir: Path):
    model_names = list(data["summary"].keys())
    labels = {m: MODEL_LABELS.get(m, m) for m in model_names}
    run_lookup, seeds = extract_fold_data(data, model_names)
    n_splits = int(data["metadata"]["cv"]["n_splits"])
    tests = statistical_tests(run_lookup, model_names, seeds, n_splits)
    composite = composite_index(data["summary"], model_names)
    figures = make_figures(data, model_names, run_lookup, seeds, data["summary"], composite, figures_dir)

    md = []
    md += ["# Relatório de desempenho preditivo", "",
           f"**Conjunto de dados:** {md_escape(data['metadata'].get('dataset_name', 'não informado'))}  ",
           f"**Alvo:** {md_escape(', '.join(data['metadata'].get('target', [])))}  ",
           f"**Data de geração:** {datetime.now(timezone.utc).strftime('%d/%m/%Y %H:%M UTC')}  ",
           f"**Arquivo de resultados analisado:** `{input_path.name}`", "",
           "> **Resumo executivo.** A avaliação comparou quatro modelos de regressão em validação cruzada 5-fold repetida com cinco sementes, para 25 avaliações pareadas por modelo. O índice composto é relativo ao conjunto de modelos analisado; as conclusões inferenciais devem considerar a dependência inerente à validação cruzada.", ""]

    md += ["## 1. Dados e protocolo experimental", "",
           f"Foram analisadas **{data['metadata'].get('rows_used', '—')} observações**, com **{len(data['metadata'].get('features', []))} atributos preditores** e o alvo **{md_escape(', '.join(data['metadata'].get('target', [])))}**. As sementes foram `{', '.join(map(str, seeds))}` e cada repetição utilizou {n_splits} folds com embaralhamento. O arquivo JSON contém as previsões e os valores observados por fold; as predições são out-of-fold.", "",
           "A avaliação reutiliza as divisões armazenadas no JSON. O script original combinou as partições retornadas por `read_data.py` antes da validação cruzada para incluir todas as observações; padronização foi ajustada dentro de cada fold por pipelines, evitando vazamento da escala entre treino e validação.", "",
           "### Modelos avaliados", "",
           "| Modelo | Configuração registrada |", "|---|---|"]
    configs = data["metadata"].get("model_configuration", {})
    for model in model_names:
        md.append(f"| {labels[model]} | {md_escape(configs.get(model, 'Configuração não registrada'))} |")
    md += ["", "**Nota terminológica:** como UCS é uma variável contínua, o modelo de margem utilizado é **SVR** (Support Vector Regression), variante de regressão do SVC; um classificador SVC não seria apropriado sem discretizar o alvo.", ""]

    md += ["## 2. Desempenho preditivo", "",
           "Valores apresentados como **média ± desvio-padrão entre folds** (25 valores por modelo). R² é adimensional; RMSE está na unidade do alvo (MPa para UCS); MAPE é apresentado em porcentagem. Valores menores de RMSE/MAPE e maiores de R² são preferíveis.", "",
           "| Modelo | R² (média ± DP) | RMSE (média ± DP) | MAPE (média ± DP) |", "|---|---:|---:|---:|"]
    for model in model_names:
        cells = []
        for metric in METRICS:
            cell = data["summary"][model][metric]
            cells.append(f"{fmt(float(cell['mean_across_all_25_folds']))} ± {fmt(float(cell['std_across_all_25_folds']))}")
        md.append(f"| {labels[model]} | {cells[0]} | {cells[1]} | {cells[2]} |")

    md += ["", "### Sensibilidade entre sementes", "",
           "Médias dos cinco folds dentro de cada semente. Essa decomposição ajuda a inspecionar a variabilidade entre repetições; não representa cinco conjuntos de teste independentes.", "",
           "| Modelo | Semente | R² médio | RMSE médio | MAPE médio (%) |", "|---|---:|---:|---:|---:|"]
    for model in model_names:
        seed_means = {}
        for seed in seeds:
            folds = run_lookup[(model, seed)]
            seed_means[seed] = {metric: float(np.mean([fold["metrics"][metric] for fold in folds])) for metric in METRICS}
        for seed in seeds:
            sm = seed_means[seed]
            md.append(f"| {labels[model]} | {seed} | {fmt(sm['r2'])} | {fmt(sm['rmse'])} | {fmt(sm['mape_percent'])} |")

    fig_paths = [Path(p) for p in figures]
    md += ["", "### Figuras", "",
           "![Distribuição das métricas por modelo](" + Path(__import__('os').path.relpath(fig_paths[0], output_path.parent)).as_posix() + ")", "",
           "**Figura 1.** Distribuições por fold das métricas de desempenho. O losango representa a média.", "",
           "![Valores observados versus previstos](" + Path(__import__('os').path.relpath(fig_paths[1], output_path.parent)).as_posix() + ")", "",
           "**Figura 2.** UCS observada versus prevista, agregando as predições out-of-fold das cinco sementes. A linha tracejada indica concordância ideal.", ""]

    md += ["## 3. Comparações estatísticas", "",
           "### Procedimento", "",
           f"As comparações pareadas utilizaram os mesmos {len(seeds) * n_splits} folds para todos os modelos. Para cada par, foi aplicado o **teste t corrigido para validação cruzada repetida de Nadeau–Bengio**, com correção da variância pela razão entre tamanhos de validação e treino e graus de liberdade *N*−1. Os testes foram bicaudais. Os valores de *p* foram ajustados pelo método **Holm–Bonferroni separadamente dentro de cada métrica** (seis comparações por métrica). Na diferença reportada, valores positivos favorecem o primeiro modelo: para RMSE e MAPE a direção foi invertida para representar utilidade.", "",
           "O teste global de Friedman é apresentado como **exploratório**, pois folds repetidos compartilham observações e não são independentes. Portanto, seus valores de *p* não devem ser interpretados como se houvesse 25 amostras independentes. O teste t corrigido reduz, mas não elimina, as limitações inferenciais da validação cruzada repetida.", ""]
    for metric, spec in METRICS.items():
        omnibus = tests[metric]["friedman_exploratory"]
        md += [f"### {spec['label']}", "",
               (f"Friedman exploratório: χ² = {fmt(omnibus['statistic'], 3)}, *p* = {p_fmt(omnibus['p_value'])}." if omnibus['p_value'] is not None else "Friedman exploratório: não calculável para estes resultados."), "",
               "| Comparação (A vs. B) | Diferença média de utilidade (A−B) | *t* corrigido | gl | *p* bruto | *p* Holm | Conclusão (α = 0,05) |",
               "|---|---:|---:|---:|---:|---:|---|"]
        for row in tests[metric]["pairwise_corrected_t"]:
            conclusion = "Diferença significativa" if row["significant_005"] else "Sem evidência de diferença significativa"
            md.append(f"| {labels[row['model_a']]} vs. {labels[row['model_b']]} | {fmt(row['mean_difference_favoring_a'], 4)} | {fmt(row['t_statistic'], 3)} | {row['df']} | {p_fmt(row['p_value'])} | {p_fmt(row['p_holm'])} | {conclusion} |")
        md.append("")

    md += ["## 4. Índice composto de desempenho", "",
           "Para resumir as três métricas em uma medida descritiva única, foi calculado um **Índice Composto Relativo (ICR; 0–100)**. Primeiro, as médias dos folds de cada métrica foram normalizadas por min–max entre os quatro modelos; R² foi orientado para que maior fosse melhor e RMSE/MAPE para que menor fosse melhor. O ICR é a média aritmética dos três componentes, com pesos iguais.", "",
           "| Modelo | Componente R² | Componente RMSE | Componente MAPE | ICR (0–100) |", "|---|---:|---:|---:|---:|"]
    for model in sorted(model_names, key=lambda m: composite[m]["score"], reverse=True):
        comp = composite[model]["components"]
        md.append(f"| {labels[model]} | {fmt(comp['r2'], 1)} | {fmt(comp['rmse'], 1)} | {fmt(comp['mape_percent'], 1)} | **{fmt(composite[model]['score'], 1)}** |")
    md += ["", "![Índice composto](" + Path(__import__('os').path.relpath(fig_paths[2], output_path.parent)).as_posix() + ")", "",
           "**Figura 3.** Índice composto relativo e média de desempenho normalizado. Pontuações dependem dos modelos incluídos e não devem ser comparadas diretamente entre estudos ou conjuntos de candidatos diferentes. O ICR não substitui a análise das métricas individuais nem os testes estatísticos.", ""]

    best_model = max(composite, key=lambda m: composite[m]["score"])
    best_label = labels[best_model]
    md += ["## 5. Interpretação e limitações", "",
           f"No conjunto de candidatos avaliado, **{best_label}** obteve o maior ICR. A interpretação do melhor modelo deve permanecer conjunta: R² descreve variância explicada, enquanto RMSE e MAPE refletem escalas e aspectos distintos do erro. Consulte a tabela de métricas e os testes pareados antes de concluir superioridade.", "",
           "1. O ICR é dependente do conjunto de modelos e dos pesos iguais escolhidos; trata-se de uma síntese descritiva, não de um critério inferencial.",
           "2. A validação cruzada repetida não equivale a validação externa independente. Folds sobrepostos e reutilização das observações introduzem dependência entre resultados.",
           "3. Os hiperparâmetros registrados foram usados sem busca/tuning aninhado. Comparações após seleção de hiperparâmetros exigiriam validação aninhada para estimar generalização sem viés de seleção.",
           "4. O MAPE é interpretável para alvos não nulos; qualquer observação com alvo zero foi excluída do denominador e contabilizada por fold no JSON.",
           "5. As conclusões se limitam ao conjunto de dados, às configurações e ao protocolo registrados no arquivo de resultados.", ""]
    reference = data["metadata"].get("dataset_reference")
    md += ["## 6. Reprodutibilidade", "",
           f"Entrada: `{input_path.name}`. O arquivo de entrada preserva configurações, sementes, métricas e previsões por fold. Gerador: `generate_report.py`. Para reproduzir: `python generate_report.py --input {input_path.name} --output {output_path.name}`.", ""]
    if reference:
        md += ["Referência associada ao conjunto de dados: " + str(reference), ""]
    md += ["---", "", "*Relatório gerado automaticamente para análise e preparação de manuscrito. Recomenda-se revisar a adequação do protocolo estatístico e a referência primária dos dados antes da submissão a periódico.*", ""]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(md), encoding="utf-8")
    return tests, composite, figures


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=base / "results.json", help="JSON gerado por run_models.py")
    parser.add_argument("--output", type=Path, default=base / "relatorio_desempenho.md", help="caminho do relatório Markdown")
    parser.add_argument("--figures-dir", type=Path, default=None, help="diretório das figuras (padrão: <pasta do relatório>/figures)")
    args = parser.parse_args()
    input_path = resolve_input(args.input)
    output_path = args.output.resolve()
    figures_dir = (args.figures_dir.resolve() if args.figures_dir else output_path.parent / "figures")
    data = json.loads(input_path.read_text(encoding="utf-8"))
    for key in ("metadata", "summary", "runs"):
        if key not in data:
            raise ValueError(f"JSON inválido: campo obrigatório ausente: {key}")
    tests, composite, figures = generate_report(data, input_path, output_path, figures_dir)
    print(f"Relatório: {output_path}")
    print(f"Figuras: {figures_dir}")
    print("Índice composto:")
    for model, result in sorted(composite.items(), key=lambda item: item[1]["score"], reverse=True):
        print(f"  {MODEL_LABELS.get(model, model)}: {result['score']:.2f}/100")
    print("Testes estatísticos gerados: Friedman exploratório e comparações pareadas corrigidas com Holm por métrica.")


if __name__ == "__main__":
    main()
