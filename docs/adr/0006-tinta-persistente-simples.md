# ADR 0006 — Linha C: diff simples antes/depois não separa tinta persistente

Data: 2026-12-06. Status: experimental; **rejeitado na forma simples**.

## Contexto

A Linha C do spec propõe usar o papel retificado como memória física: comparar uma região antes da escrita e depois que a mão/caneta sai, confirmando tinta persistente sem usar essa evidência para iniciar traço. A lição negativa do `PageDiffEngine` exige provar primeiro que o sinal não é apenas sombra, homografia residual ou ruído.

## Medição offline

Vídeo dev `WIN_20261205_19_22_38_Pro.mp4` (fora do git), com cantos acompanhados frame a frame pelo `PaperTracker` (`paper_locked=1208/1208`). Os patches foram retificados para uma folha canônica `420×594` e filtrados em escala alta (`gray - GaussianBlur(gray, sigma=9)`) para reduzir sombra suave.

Para cada trecho anotado `touch` com pelo menos 3 pontos, escolhemos:

- frame “antes”: primeiro frame anterior em que a ponta anotada estava fora do bbox expandido;
- frame “depois”: primeiro frame posterior em que a ponta anotada estava fora do bbox expandido;
- controle pareado: o **mesmo bbox**, comparando dois frames anteriores à escrita (`before-30` vs `before`).

Assim, o controle mede homografia residual, ruído, sombra e movimento sem deposição nova de tinta.

| trecho touch | positivo q90 | positivo frac>10 | controle q90 | controle frac>10 |
| --- | ---: | ---: | ---: | ---: |
| 228–448 | 13,94 | 0,138 | 11,37 | 0,129 |
| 464–520 | 16,07 | 0,276 | 26,39 | 0,374 |
| 568–584 | 2,17 | 0,055 | 8,00 | 0,087 |
| 1018–1045 | 19,46 | 0,235 | 17,82 | 0,238 |

## Decisão

Não implementar diff persistente simples no pipeline. O sinal positivo não separa do controle pareado; em dois casos o controle é comparável ou maior que o positivo. Transformar isso em produção exigiria empilhar limiares frágeis de intensidade, exatamente o que a constituição do projeto proíbe.

A ideia física da Linha C não está provada como falsa em absoluto — apenas esta versão simples de diff/high-pass em bbox é insuficiente. Uma retomada precisa primeiro melhorar o regime de medição: homografia subpixel estável, máscara real de mão/caneta, alinhamento temporal estritamente fora da região e comparação contra tinta esperada pela trajetória. Sem isso, não há evidência para escrever o componente.

## Limitações

- Apenas 4 trechos `touch` tinham frames anotados fora da região antes/depois dentro do vídeo.
- Rótulos são por IA e esparsos; a ausência da ponta dentro do bbox não garante ausência completa dos dedos.
- O filtro high-pass e a fração `>10` foram usados apenas para medir o sinal, não promovidos como parâmetros de produção.
