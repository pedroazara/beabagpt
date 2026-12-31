"""Salva em resultados/ o que cada fase produz: placar, amostra, gráfico e pesos."""

import csv

import torch

from comum.texto import RAIZ

RESULTADOS = RAIZ / "resultados"
PLACAR = RESULTADOS / "placar.csv"
COLUNAS = ["fase", "modelo", "parametros", "loss_treino", "loss_validacao"]


def ler_placar():
    """Devolve as linhas do placar: uma lista de dicionários, com os valores em texto."""
    if not PLACAR.exists():
        return []
    with open(PLACAR, encoding="utf-8", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def salvar_no_placar(fase, modelo, parametros, loss_treino, loss_validacao):
    """Acrescenta um modelo ao placar. Se ele já estiver lá, substitui a linha antiga."""
    nova = {
        "fase": str(fase),
        "modelo": modelo,
        "parametros": parametros,
        "loss_treino": f"{loss_treino:.4f}",
        "loss_validacao": f"{loss_validacao:.4f}",
    }

    linhas = []
    for linha in ler_placar():
        if (linha["fase"], linha["modelo"]) != (nova["fase"], nova["modelo"]):
            linhas.append(linha)
    linhas.append(nova)
    linhas.sort(key=lambda linha: int(linha["fase"]))    # não muda a ordem dentro da fase

    RESULTADOS.mkdir(exist_ok=True)
    with open(PLACAR, "w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=COLUNAS, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(linhas)


def salvar_amostra(nome, descricao, texto):
    """Salva um texto gerado em resultados/amostras/, com a descrição na primeira linha."""
    destino = RESULTADOS / "amostras" / f"{nome}.txt"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(f"{descricao}\n\n{texto}\n", encoding="utf-8", newline="\n")
    return destino


def salvar_grafico(nome, figura):
    """Salva uma figura do matplotlib em resultados/graficos/."""
    destino = RESULTADOS / "graficos" / f"{nome}.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(destino, dpi=130, bbox_inches="tight")
    return destino


def salvar_modelo(nome, pesos, caracteres):
    """Salva os pesos em resultados/modelos/, que fica fora do Git.

    pesos: dicionário nome -> tensor, por exemplo {"W": W}.
    O vocabulário vai junto, porque sem ele os números não querem dizer nada.
    """
    destino = RESULTADOS / "modelos" / f"{nome}.pt"
    destino.parent.mkdir(parents=True, exist_ok=True)
    na_cpu = {chave: tensor.detach().cpu() for chave, tensor in pesos.items()}
    torch.save({"pesos": na_cpu, "caracteres": caracteres}, destino)
    return destino


def carregar_modelo(nome):
    """Devolve (pesos, caracteres) de um modelo salvo com salvar_modelo."""
    salvo = torch.load(RESULTADOS / "modelos" / f"{nome}.pt")
    return salvo["pesos"], salvo["caracteres"]
