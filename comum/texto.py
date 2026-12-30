"""Texto e vocabulário, iguais para todas as fases.

A limpeza do livro é feita em fases/f0_texto/explorar.ipynb.
"""

from pathlib import Path

# A pasta beabagpt/, qualquer que seja o lugar de onde o código é rodado
RAIZ = Path(__file__).resolve().parent.parent
CAMINHO_LIMPO = RAIZ / "dados" / "limpo" / "dom-casmurro.txt"


def ler_texto():
    """Devolve o romance limpo, inteiro, em uma string."""
    with open(CAMINHO_LIMPO, encoding="utf-8") as arquivo:
        return arquivo.read()


def criar_vocabulario(texto):
    """Devolve a lista de caracteres (número -> letra) e o dicionário (letra -> número)."""
    # sorted: um set não tem ordem garantida, e os números não podem mudar entre execuções
    caracteres = sorted(set(texto))

    caractere_para_num = {}
    for i, caractere in enumerate(caracteres):
        caractere_para_num[caractere] = i

    return caracteres, caractere_para_num


def codificar(texto, caractere_para_num):
    """Transforma uma string em uma lista de números.

    Um caractere fora do vocabulário dá KeyError, de propósito.
    """
    lista_num = []
    for caractere in texto:
        lista_num.append(caractere_para_num[caractere])
    return lista_num


def decodificar(texto_codificado, caracteres):
    """Transforma uma lista de números de volta em string."""
    lista_caractere = []
    for num in texto_codificado:
        lista_caractere.append(caracteres[num])
    return "".join(lista_caractere)
