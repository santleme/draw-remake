# ADR 0005 — Linha B: gradientes + Lucas-Kanade não é fonte de ponta de produção no estado atual

Data: 2026-12-06. Status: experimental; **rejeitado para produção no estado atual**.

## Contexto

O spec `docs/plans/hybrid-perception-pivot-spec.md` pede uma Linha B matemática, sem limiares de cor/saturação, usando gradientes, Lucas-Kanade em ROI e geometria da caneta. A régua precisa ser vídeo real nunca usado para ajustar o algoritmo, com seeds oráculo apenas para medir rastreamento local — não aquisição automática.

Implementamos:

- `src/tracking/gradient_pen_tracker.cpp`: Lucas-Kanade translacional em ROI, porta opcional de coerência de eixo por tensor de estrutura e estado `coasting` curto **sem publicar posição**;
- `src/app/gradient_eval_main.cpp`: harness que decodifica o vídeo uma única vez em ordem sequencial e executa várias seeds independentes;
- `tools/evaluate/gradient_track_eval.py`: seleção de seeds anotadas e métricas por horizonte/gap.

Nenhum limiar de cor, saturação ou tipo de instrumento foi adicionado. Um atalho de seek em MP4 foi removido porque `CAP_PROP_POS_FRAMES` não reproduziu bit-a-bit os frames da leitura sequencial em H.264; evidência que depende do frame exato não pode usar esse atalho.

## Medição

Vídeos fora do git. Cantos fixos vêm das anotações. `within15` conta acertos de até 15 px sobre **todos os alvos visíveis futuros**, inclusive quando o tracker já morreu; `within/pred` conta apenas frames em que ele publicou posição. Seeds são frames anotados visíveis, stride 8 no dev e 4 no holdout, horizonte 64.

| vídeo / variante | coverage | within15/targets | within15/pred | erro mediano | p90 | sobrevivência ≥16f | p95 update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev `WIN_20261205_19_22_38`, p64 no-axis + coast, template adaptativo | 83/201 = 0,413 | 0,279 | 0,675 | 10,95 px | 29,38 px | 0,526 | 2,16 ms |
| dev, p64 no-axis + coast, template fixo | 70/201 = 0,348 | 0,264 | 0,757 | 5,82 px | 18,99 px | 0,421 | — |
| dev, p64 axis gate + coast, template fixo | 45/201 = 0,224 | 0,179 | 0,800 | 5,66 px | 18,65 px | 0,316 | — |
| holdout `WIN_20261205_21_05_33`, p64 no-axis + coast, template adaptativo | 32/47 = 0,681 | 0,617 | 0,906 | 3,48 px | 12,57 px | 0,625 | 2,28 ms |
| holdout, p64 axis gate + coast, template adaptativo | 20/47 = 0,426 | 0,383 | 0,900 | 3,33 px | 11,92 px | 0,438 | 2,55 ms |

Sem `coasting`, no dev p64 no-axis a cobertura caiu para 0,189 e `within15/targets` para 0,139. O `coasting` melhora continuidade, mas piora a pureza das posições publicadas porque o tracker às vezes reancora em sombra/mão. Em ambos os vídeos, `hidden_false_visible_rate` foi 0 neste harness porque `coasting` nunca publica posição.

A porta de eixo por tensor de estrutura reduziu cobertura sem ganho relevante de erro. Ela não foi promovida: em escrita real a janela é dominada por dedos e sombra, então a coerência não isola a caneta.

A ablação de template fixo confirmou parcialmente o mecanismo de deriva do template adaptativo: quando publica posição, o erro mediano no dev cai de 10,95 para 5,82 px e a pureza sobe de 0,675 para 0,757. Mas `within15/targets` não melhora (0,279→0,264) e a cobertura cai (0,413→0,348). Portanto template fixo é uma ablação útil para diagnóstico, não uma correção suficiente.

## Evidências negativas que não viraram código

- Lucas-Kanade ingênuo de ponto único em intensidade deriva dezenas a centenas de pixels quando não há morte honesta do tracker.
- Transformar o sinal para magnitude de gradiente, high-pass ou Laplaciano piorou o protótipo offline; não há justificativa para adicionar esses canais.
- Velocidade instantânea não separa deriva de movimento real: vários erros grandes são derivas suaves com jump pequeno. Um gate de jump seria heurística sem evidência.
- Relaxar residual LK apenas faz o template continuar vivo por mais tempo em evidência errada; não melhora honestidade.

## Decisão

1. Manter o harness e o tracker apenas como experimento explícito (`--pen-gradient` / `drawremake_gradient_eval`), nunca como fonte padrão de ponta.
2. Não promover a Linha B atual para produção nem usar sua posição para tinta sem uma evidência independente de reancoragem.
3. Não adicionar mais heurísticas de cor, saturação, high-pass ou limiar de velocidade a este rastreador.
4. A próxima comparação deve usar a mesma harness: Linha C (tinta persistente como confirmação atrasada) e/ou modelo pequeno aprendido com dados reais. Se uma geometria pura for retomada, precisa de restrição de eixo/segundo ponto e evidência de extremidade muito melhor que o tensor de estrutura local atual.

## Limitações

- As seeds são oráculo: este teste mede rastreamento local, não aquisição automática nem recuperação completa de produção.
- As anotações são por IA, com incerteza estimada de ~8 px no dev e ~5 px no holdout; portanto `within15` é uma régua tolerante, não a meta final de 1–3 mm.
- O dev contém escrita densa e muito contato; o holdout é mais esparsamente anotado e mais favorável.
- As execuções independentes por seed se sobrepõem temporalmente; métricas não são amostras independentes no sentido estatístico.
- O tempo de update medido é só o tracker, não o pipeline completo. O p95 ficou abaixo do orçamento de 4 ms, mas isso não compensa a falta de precisão/cobertura.
