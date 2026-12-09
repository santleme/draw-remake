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
- A detecção global ainda depende de um contorno claro de quatro cantos.
- O ajuste local só recupera movimento dentro do raio de busca configurado.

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

Depois de `Lost`, o último quadrilátero validado continua servindo apenas como semente de busca.
Uma nova homografia só é publicada quando o ajuste atual confirma os quatro lados. Se a segmentação
global classifica o candidato como fragmento interno, ele sempre bloqueia essa readquisição local.
Um candidato sinalizado apenas pela faixa de sombra só deixa de vetar o ajuste quando está além do
envelope local (raio de busca + passo máximo) e o ajuste independente confirma os quatro lados.

No replay automático de referência (1208 frames), essa readquisição recuperou `Locked` em 853
frames, contra 826 no primeiro bloqueio estrito e 1167 em `origin/main`. Nos intervalos amostrados
da diferença, mãos cobrem uma ou mais bordas, então a homografia permanece suspensa. O replay
comparativo de ponta usa os cantos anotados fixos, portanto não mede a cobertura automática do papel;
nesse replay, `tip@15px` permaneceu em 85/150 (56,7%) e `lost_rate` em 378/1208 (31,3%), iguais a
`origin/main`. No benchmark de 1208 frames, o p95 total foi 3,06 ms contra 3,57 ms em `origin/main`;
o estágio de papel ficou em 1,34 ms p95, abaixo do orçamento de 1,5 ms.
