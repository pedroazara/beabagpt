"""Gráficos usados em mais de uma fase. Cada função devolve a figura, sem salvar."""

from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm

AZUL = "#257de0"
TINTA = "#191919"
CINZA = "#666666"
GRADE = "#e7e7e7"


def mais_comuns(texto, quantos=30):
    """Os caracteres mais comuns do texto: primeiro a pontuação, depois as letras."""
    comuns = [c for c, _ in Counter(texto).most_common(quantos)]
    return sorted(comuns, key=lambda c: (c.isalpha(), c))


def _visivel(caractere):
    return {" ": "␣", "\n": "\\n"}.get(caractere, caractere)


def _desenhar_matriz(eixo, valores, letras, maior, tamanho_letra):
    # o PowerNorm dá mais cor aos valores pequenos; senão só os pares gigantes apareceriam
    imagem = eixo.imshow(valores, cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=maior), aspect="auto")
    nomes = [_visivel(c) for c in letras]
    eixo.set_xticks(range(len(nomes)), nomes, fontsize=tamanho_letra)
    eixo.set_yticks(range(len(nomes)), nomes, fontsize=tamanho_letra)
    eixo.xaxis.tick_top()
    eixo.xaxis.set_label_position("top")
    eixo.set_xlabel("próxima letra", color=CINZA)
    eixo.set_ylabel("letra atual", color=CINZA)
    eixo.tick_params(length=0)
    eixo.spines[:].set_visible(False)
    return imagem


def grafico_contagens(contagem, letras, titulo):
    """Matriz com o número de vezes que cada par aparece."""
    valores = [[contagem[a, b] for b in letras] for a in letras]
    maior = max(max(linha) for linha in valores)

    figura, eixo = plt.subplots(figsize=(17, 13), facecolor="white")
    _desenhar_matriz(eixo, valores, letras, maior, tamanho_letra=12)
    for i, a in enumerate(letras):
        for j, b in enumerate(letras):
            n = valores[i][j]
            cor = "white" if n > 0.3 * maior else ("#333333" if n else "#999999")
            eixo.text(j, i - 0.18, _visivel(a) + _visivel(b), ha="center", va="center", color=cor, fontsize=9)
            eixo.text(j, i + 0.22, n, ha="center", va="center", color=cor, fontsize=8)
    eixo.set_title(titulo, fontsize=15, loc="left", pad=14, color=TINTA)
    return figura


def grafico_comparar_chances(tabelas, letras, titulo):
    """Matrizes de chances lado a lado, na mesma escala de cor.

    tabelas: dicionário título -> tabela, em que tabela[a][b] é a chance de b depois de a.
    """
    figura, eixos = plt.subplots(1, len(tabelas), figsize=(9 * len(tabelas), 8.5),
                                 facecolor="white", layout="constrained")
    for eixo, (nome, tabela) in zip(eixos, tabelas.items()):
        valores = [[tabela[a][b] for b in letras] for a in letras]
        imagem = _desenhar_matriz(eixo, valores, letras, 1, tamanho_letra=10)
        eixo.set_title(nome, fontsize=13, loc="left", pad=10, color=TINTA)
    barra = figura.colorbar(imagem, ax=eixos, shrink=0.6, ticks=[0, 0.05, 0.25, 0.5, 1])
    barra.ax.set_yticklabels(["0%", "5%", "25%", "50%", "100%"])
    barra.outline.set_visible(False)
    figura.suptitle(titulo, fontsize=16, x=0.01, ha="left", color=TINTA)
    return figura


def grafico_treino(losses, titulo, referencias):
    """Loss a cada passo do treino.

    referencias: dicionário nome -> loss, desenhadas como linhas tracejadas.
    """
    figura, eixo = plt.subplots(figsize=(9, 5), facecolor="white")
    eixo.plot(losses, color=AZUL, linewidth=2)
    ultimo = len(losses) - 1
    eixo.plot(ultimo, losses[-1], "o", color=AZUL, markersize=8)
    eixo.annotate(f"{losses[-1]:.3f}", (ultimo, losses[-1]), xytext=(0, 10),
                  textcoords="offset points", ha="center", color=TINTA, fontweight="bold")

    for nome, valor in referencias.items():
        eixo.axhline(valor, color=CINZA, linewidth=1, linestyle="--")
        eixo.annotate(f"{nome}: {valor:.3f}", (0.5, valor), xycoords=("axes fraction", "data"),
                      xytext=(0, -5), textcoords="offset points", ha="center", va="top", color=CINZA)

    eixo.set_ylim(min(min(losses), *referencias.values()) - 0.25, max(max(losses), *referencias.values()) + 0.1)
    eixo.set_xlabel("passo do treino", color=CINZA)
    eixo.set_ylabel("loss no treino", color=CINZA)
    eixo.grid(axis="y", color=GRADE, linewidth=0.8)
    eixo.set_axisbelow(True)
    eixo.tick_params(colors=CINZA, length=0)
    eixo.spines[["top", "right", "left"]].set_visible(False)
    eixo.spines["bottom"].set_color("#c2c2c2")
    eixo.set_title(titulo, fontsize=14, loc="left", pad=12, color=TINTA)
    return figura
