"""Fase 2: o mesmo modelo de pares, agora treinado com gradiente.

É a versão limpa de gradiente.ipynb. Para refazer os resultados da fase:

    .venv/Scripts/python.exe fases/f2_gradiente/modelo.py
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))    # a pasta beabagpt/

from comum.lotes import dividir
from comum.texto import codificar, criar_vocabulario, decodificar, ler_texto


def criar_x_y(numeros, device):
    """x: as letras atuais. y: as próximas, que o modelo deve prever."""
    x = torch.tensor(numeros[:-1], device=device)
    y = torch.tensor(numeros[1:], device=device)
    return x, y


def calcular_loss(W, x, y):
    """Média das surpresas: -log(chance dada à letra certa)."""
    chances = torch.softmax(W[x], dim=1)
    certas = chances[torch.arange(len(y), device=y.device), y]
    return -certas.log().mean()


def treinar(x, y, tamanho_vocabulario, passos=501, lr=50):
    """Começa com todas as notas em zero e devolve (W, losses), com a loss de cada passo."""
    W = torch.zeros(tamanho_vocabulario, tamanho_vocabulario, requires_grad=True, device=x.device)
    losses = []
    for _ in range(passos):
        loss = calcular_loss(W, x, y)    # chutar e medir o erro
        W.grad = None                    # apagar o gradiente anterior
        loss.backward()                  # ver para que lado corrigir cada nota
        with torch.no_grad():
            W -= lr * W.grad             # corrigir
        losses.append(loss.item())
    return W, losses


def gerar(inicio, tamanho, W, caracteres, caractere_para_num):
    """Escreve letra por letra, sorteando a próxima a partir da última."""
    numeros = codificar(inicio, caractere_para_num)
    for _ in range(tamanho):
        chances = torch.softmax(W[numeros[-1]], dim=0)
        numeros.append(torch.multinomial(chances, num_samples=1).item())
    return decodificar(numeros, caracteres)


def exportar():
    """Treina e salva o placar, a amostra, os gráficos e os pesos da fase 2."""
    from comum import exportar, graficos
    from fases.f1_contagem.modelo import contar_pares, criar_tabela
    from fases.f1_contagem.modelo import calcular_loss as loss_da_contagem

    device = "cuda" if torch.cuda.is_available() else "cpu"
    texto = ler_texto()
    texto_treino, _ = dividir(texto)
    caracteres, caractere_para_num = criar_vocabulario(texto)
    treino, validacao = dividir(codificar(texto, caractere_para_num))

    W, losses = treinar(*criar_x_y(treino, device), len(caracteres))
    W = W.detach().cpu()    # daqui em diante as contas são pequenas

    loss_treino = calcular_loss(W, *criar_x_y(treino, "cpu")).item()
    loss_validacao = calcular_loss(W, *criar_x_y(validacao, "cpu")).item()
    exportar.salvar_no_placar(2, "pares com gradiente", W.numel(), loss_treino, loss_validacao)
    exportar.salvar_modelo("f2", {"W": W}, caracteres)

    torch.manual_seed(42)
    exportar.salvar_amostra("f2", 'Fase 2: pares com gradiente | início "C", 500 letras, torch.manual_seed(42)',
                            gerar("C", 500, W, caracteres, caractere_para_num))

    # A contagem sem suavização é a menor loss de treino possível olhando uma letra só
    contagem = contar_pares(texto_treino)
    limite = loss_da_contagem(texto_treino, criar_tabela(contagem, sorted(set(texto_treino)), suavizacao=0))
    figura = graficos.grafico_treino(losses, "Fase 2: o treino se aproxima do resultado da contagem",
                                     {"limite com uma letra de contexto": limite})
    exportar.salvar_grafico("f2_treino", figura)

    chances = torch.softmax(W, dim=1).tolist()
    treinada = {a: dict(zip(caracteres, linha)) for a, linha in zip(caracteres, chances)}
    figura = graficos.grafico_comparar_chances(
        {"Fase 1: contada": criar_tabela(contagem, caracteres), "Fase 2: treinada": treinada},
        graficos.mais_comuns(texto_treino), "Chance da próxima letra: contar e treinar dão quase a mesma tabela")
    exportar.salvar_grafico("f2_comparacao", figura)

    print(f"fase 2: treino {loss_treino:.4f}, validação {loss_validacao:.4f}, limite {limite:.4f}")


if __name__ == "__main__":
    exportar()
