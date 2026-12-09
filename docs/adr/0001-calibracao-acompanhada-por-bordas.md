# ADR 0001 — Folha: calibração manual acompanhada pelas bordas

Data: 2026-12-05. Status: aceito para o replay.

## Contexto

No primeiro fixture real (`data/annotations/WIN_20261205_19_22_38_Pro.jsonl`, vídeo fora do git),
a detecção automática por Otsu + maior contorno errou cantos em até ~713 px quando braços cobriam
a folha. Cantos fixos erram até ~44 px porque a folha se move.

## Decisão

`--track-paper-corners` calibra os quatro cantos uma vez e refina cada borda a cada frame
(transição claro→escuro ao longo da normal, consenso determinístico, interseção das retas).
Exige pelo menos três bordas com evidência e limita o salto por frame; sem isso o estado é
`degraded` por poucos frames e depois `lost`, sem homografia.

Quando os candidatos mais forte e mais próximo do prior parecem separar papel de fundo, mas ambos
continuam ambíguos e apontam para linhas distintas, o tracker não promove nenhum deles. O quad
inteiro fica sem medição nesse frame e `PaperTracker` não publica homografia. Isso prefere uma pausa
temporária no endereço dos traços a mover o mapa para uma regra impressa; a medição volta quando uma
borda física ganha evidência externa não ambígua.

## Medição (18 frames anotados, 16 cantos)

| modo | mediana (px) | máximo (px) |
| --- | ---: | ---: |
| automático | 8,1 | 712,8 |
| cantos fixos | 12,9 | 44,1 |
| acompanhado | 1,6 | 7,8 |

## Limitações

- Anotações feitas por agente (incerteza estimada ~8 px nos cantos), sem revisão humana.
- Um único vídeo; parâmetros não foram validados em conjunto separado.
- Pressupõe folha clara sobre fundo escuro (contraste mínimo de 35 níveis).
- A aquisição automática continua sem correção.
- Reaquisição só funciona se a folha voltar a até ~24 px das últimas bordas verificadas.
