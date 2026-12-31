"""Fase 1: modelo de pares de letras, feito só com contagem.

É a versão limpa de contagem.ipynb. Para refazer os resultados da fase:

    .venv/Scripts/python.exe fases/f1_contagem/modelo.py
"""

import random
import sys
from collections import Counter
from math import log
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))    # a pasta beabagpt/

from comum.lotes import dividir
from comum.texto import criar_vocabulario, ler_texto


def contar_pares(texto):
    """Conta quantas vezes cada par (atual, próxima) aparece."""
    return Counter(zip(texto, texto[1:]))


def criar_tabela(contagem, caracteres, suavizacao=1):
    """Transforma contagens em chances: tabela[atual][proxima].

    A suavização é somada a todos os pares, para nenhuma chance ser zero.
    """
    tabela = {}
    for atual in caracteres:
        vezes = {proxima: contagem[atual, proxima] + suavizacao for proxima in caracteres}
        soma = sum(vezes.values())
        tabela[atual] = {proxima: n / soma for proxima, n in vezes.items()}
    return tabela


def calcular_loss(texto, tabela):
    """Cross-entropy: a média das surpresas, -log(chance dada à letra certa)."""
    soma = 0
    for atual, proxima in zip(texto, texto[1:]):
        soma -= log(tabela[atual][proxima])
    return soma / (len(texto) - 1)


def gerar(inicio, tamanho, tabela):
    """Escreve letra por letra, sorteando a próxima a partir da última."""
    texto_gerado = inicio
    for _ in range(tamanho):
        chances = tabela[texto_gerado[-1]]
        texto_gerado += random.choices(list(chances), weights=list(chances.values()))[0]
    return texto_gerado


def exportar():
    """Salva o placar, a amostra e o gráfico da fase 1."""
    from comum import exportar, graficos

    texto = ler_texto()
    treino, validacao = dividir(texto)
    caracteres, _ = criar_vocabulario(texto)
    contagem = contar_pares(treino)
    tabela = criar_tabela(contagem, caracteres)

    chute = log(len(caracteres))    # a mesma chance para todos os caracteres
    exportar.salvar_no_placar(0, "chute uniforme", 0, chute, chute)

    loss_treino = calcular_loss(treino, tabela)
    loss_validacao = calcular_loss(validacao, tabela)
    exportar.salvar_no_placar(1, "contagem de pares", len(caracteres) ** 2, loss_treino, loss_validacao)

    random.seed(42)
    exportar.salvar_amostra("f1", 'Fase 1: contagem de pares | início "C", 500 letras, random.seed(42)',
                            gerar("C", 500, tabela))

    figura = graficos.grafico_contagens(contagem, graficos.mais_comuns(treino),
                                        "Pares de letras em Dom Casmurro (treino)")
    exportar.salvar_grafico("f1_pares", figura)

    print(f"fase 1: treino {loss_treino:.4f}, validação {loss_validacao:.4f}")


if __name__ == "__main__":
    exportar()
