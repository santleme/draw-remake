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

## Atualização — redetecção automática após perda (2026-12-09)

O `PaperTracker` automático pode adquirir uma folha completa mesmo quando ela reaparece dentro do
último quadrilátero. Com uma referência validada, uma detecção é retida como fragmento se seu centro
continua dentro dessa referência e exatamente três lados correspondem às bordas antigas; isso evita
promover a margem de uma sombra que esconde o quarto lado. Um contorno completo com quatro lados
novos continua elegível para reacquisição, mesmo com deslocamento maior que a janela local. O modo
`--track-paper-corners` permanece limitado ao acompanhamento local dos cantos calibrados.

Quando as quatro bordas estão visíveis e corroboradas, o acompanhamento automático atualiza a
homografia no próprio frame antes da emissão dos pontos. O sistema não remapeia pontos antigos
depois de corrigir a folha.

No replay de referência em modo automático, a exigência reduziu a publicação de `Locked` de
1167/1208 para 826/1208 frames e aumentou `pen_lost` de 420 para 633 frames, porque o mapa fica
suspenso quando as bordas não podem ser confirmadas. A avaliação `sequential_replay.py` usa os
cantos anotados e, portanto, não mede esse custo de cobertura automática. Essa perda de cobertura é
o trade-off explícito para não gravar tinta com uma homografia apoiada em apenas três lados.
