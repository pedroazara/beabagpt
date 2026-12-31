# BeabáGPT

Um mini-GPT construído do zero, que aprende a prever a **próxima letra** de *Dom Casmurro*, de Machado de Assis.

O objetivo é entender redes neurais até chegar aos transformers. O mesmo problema é resolvido várias vezes: cada versão esbarra em um limite, e o conceito seguinte aparece para resolvê-lo. Todas usam o mesmo texto e a mesma divisão de treino e validação, para que as losses sejam comparáveis.

## Resultados até agora

| Fase | Modelo | Parâmetros | Loss no treino | Loss na validação |
|---|---|---|---|---|
| – | Chute uniforme | 0 | 4,522 | 4,522 |
| 1 | Contagem de pares | 8.464 | 2,328 | **2,337** |
| 2 | Pares com gradiente | 8.464 | 2,346 | 2,356 |

A loss é a *cross-entropy*: a surpresa média do modelo com a letra que realmente veio. Quanto menor, melhor. Uma loss de 2,337 equivale a ficar em dúvida entre umas 10 letras a cada passo, em vez das 92 do vocabulário.

Os números completos estão em [`resultados/placar.csv`](resultados/placar.csv).

### Fase 1: contar

Só com a frequência dos pares de letras já aparecem regras do português: depois de `q` vem `u`, e `ç` nunca vem antes de `e` ou `i`.

![Matriz com a contagem dos pares de letras](resultados/graficos/f1_pares.png)

### Fase 2: treinar

Começando do zero e corrigindo os erros com o gradiente, o modelo chega quase ao mesmo resultado, sem contar nada.

![Loss caindo durante o treino, até perto do limite de 2,314](resultados/graficos/f2_treino.png)

![Chances contadas e treinadas, lado a lado](resultados/graficos/f2_comparacao.png)

### Textos gerados

Os dois modelos enxergam uma letra só, então o texto soa como português, mas quase não tem palavras. Amostras: [fase 1](resultados/amostras/f1.txt) e [fase 2](resultados/amostras/f2.txt).

## Fases

| Fase | Desafio | Situação |
|---|---|---|
| [0. Texto](fases/f0_texto/explorar.ipynb) | Limpar o livro e transformar letras em números | Pronta |
| [1. Contagem](fases/f1_contagem/contagem.ipynb) | Gerar texto só com frequências de pares | Pronta |
| [2. Gradiente](fases/f2_gradiente/gradiente.ipynb) | Chegar ao mesmo resultado treinando | Pronta |
| 3. MLP | Usar 8 letras de contexto | A fazer |
| 4. RNN | Dar memória à rede | A fazer |
| 5. Atenção | Escrever uma cabeça de atenção à mão | A fazer |
| 6. Transformer | Empilhar os blocos, sem `nn.Transformer` | A fazer |
| 7. App | Escalar e criar uma telinha | A fazer |

## Como rodar

É preciso ter o Python 3.13 ou mais novo e o [uv](https://docs.astral.sh/uv/). Na pasta do projeto:

```powershell
uv sync
```

O `pyproject.toml` instala o PyTorch com suporte a placas NVIDIA. Sem placa, o código usa o processador.

Para refazer os resultados de uma fase:

```powershell
uv run python fases/f1_contagem/modelo.py
uv run python fases/f2_gradiente/modelo.py
```

Cada comando atualiza o placar, a amostra e os gráficos da sua fase.

## Estrutura

```
beabagpt/
├── dados/
│   ├── bruto/            # o livro original, nunca editado
│   └── limpo/            # pronto para treinar, gerado pela fase 0
├── comum/
│   ├── texto.py          # leitura, vocabulário, codificar e decodificar
│   ├── lotes.py          # divisão em treino e validação
│   ├── graficos.py       # matrizes de pares e curva de treino
│   └── exportar.py       # salva placar, amostras, gráficos e pesos
├── fases/                # uma pasta por fase: notebook passo a passo e modelo.py
└── resultados/
    ├── placar.csv
    ├── amostras/         # textos gerados
    ├── graficos/
    └── modelos/          # pesos, fora do Git
```

## Decisões

- **Um caractere é um token.** O vocabulário tem 92 caracteres.
- **Ortografia original**, com "elle" e "theatro", sem misturar com textos atuais.
- **Quebras de linha:** as que só marcavam a largura da página viraram espaço; as de parágrafo ficaram como `\n\n`. Os poucos versos do livro também viraram uma linha só.
- **Marcas de itálico e negrito** da digitalização foram removidas; os caracteres raros do livro ficaram.
- **Validação = os 10% finais do livro**, em um bloco só. Sortear letras deixaria a resposta quase visível nas letras vizinhas.

## Fontes

- Texto: [*Dom Casmurro*, Projeto Gutenberg, eBook 55752](https://www.gutenberg.org/ebooks/55752)
- Percurso parecido, que serviu de referência: [makemore](https://github.com/karpathy/makemore), de Andrej Karpathy
