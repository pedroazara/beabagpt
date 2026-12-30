"""Divisão em treino e validação, igual para todas as fases."""


def dividir(dados, fracao_treino=0.9):
    """Devolve (treino, validacao): o começo e o final dos dados, sem embaralhar.

    Funciona com o texto (string) ou com a lista de números.
    """
    corte = int(fracao_treino * len(dados))
    treino = dados[:corte]
    validacao = dados[corte:]
    return treino, validacao
