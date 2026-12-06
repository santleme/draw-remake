# ADR 0002 — Sistema 1 local de diff persistente e gatilho de commit na folha

- **Status:** Substituído por `src/ink/stroke_commit_trigger.hpp` (implementação clássica `PageDiffEngine` removida por gerar falsos positivos em mão parada no vídeo real; vide `AGENTS.md §0`)
- **Data:** 2026-12-05
- **Contexto:** Arquitetura Sistema 1 (local, 30–60 FPS, CPU-only) → Sistema 2 (VLM grande sob demanda).

## 1. Problema

Enviar vídeo contínuo para um VLM grande desperdiça tokens, adiciona latência e gera alucinações porque a maioria dos frames contém mão na frente, sombra ou borrão de movimento. Além disso, VLMs ainda erram ancoragem espacial precisa (*grounding*) em folhas densas.

Ao mesmo tempo, tentar treinar um modelo pequeno para classificar taxonomia de objetos na mão (lápis, caneta esferográfica, lapiseira, marca-texto, borracha) desperdiça capacidade e latência.

## 2. Decisão

Introduzir o módulo `PageDiffEngine` operando no **plano retificado da folha** (fornecido por `PaperState::image_to_normalized`) para resolver apenas 3 perguntas mínimas:

1. **Estado da ação na folha:** `Initializing`, `Idle`, `Active` (movimento/oclusão), `Settling` (mão saindo / estabilizando), `PageMoved`.
2. **Separação oclusão temporária vs. mudança persistente:** sem taxonomia de objeto na mão.
   - A folha é retificada para uma grade fixa de baixa/média resolução (padrão `640×904`, proporção A4).
   - Aplica-se **normalização de iluminação local** (subtração/divisão por fundo suave de baixa frequência) para que sombras suaves ou variação de exposição não virem falsa tinta.
   - Regiões com movimento frame-a-frame ou oclusão ativa **nunca** atualizam o modelo de página limpa (`clean_page`).
   - Apenas quando a folha/região fica estável (sem movimento) por `settle_frames` consecutivos (ou `settle_duration_ns`), compara-se a imagem estável atual com o `clean_page`:
     - Se voltou ao estado anterior → era oclusão/sombra temporária (zero disparo).
     - Se ficou persistentemente mais escura → `NewInk`.
     - Se ficou persistentemente mais clara onde havia tinta → `ErasedOrCrossed`.
     - Se a mudança persistente cobrir fração global alta da folha (ex: ≥ 25%) → `PageReplaced` e reinicialização do `clean_page`.
3. **Endereço espacial e recorte limpo (*commit*):**
   - Componentes conectados próximos são agrupados (dilatação de margem semântica) em um ou mais `PageDiffEvent` contendo:
     - `kind`: `NewInk` | `ErasedOrCrossed` | `PageReplaced`
     - `bbox_normalized`: `[x1, y1, x2, y2]` em `[0, 1]`
     - `after_crop`: recorte retificado RGB/BGR nítido com margem de contexto (para o VLM ler)
     - `before_crop`: recorte da mesma região antes da mudança (essencial em rasuras/correções)
     - `changed_area_fraction` e `confidence` em `[0, 1]`.

## 3. Contratos e limites

- Nenhum tipo OpenCV (`cv::Mat`) é exposto no header público `page_diff_engine.hpp`.
- `PageDiffEngine` é 100% determinístico: depende apenas de `FramePacket`, `PaperState` (e opcionalmente `PenObservation` para reforçar atividade) e timestamps injetados.
- Nenhum I/O, rede ou chamada de VLM acontece dentro do `PageDiffEngine`; ele apenas emite `PageDiffUpdate` com eventos prontos para serialização JSONL ou consumo assíncrono em worker offline.

## 4. Trade-offs e limitações conhecidas

- **Latência de commit:** exige janela de estabilização (`settle_frames` / `settle_duration_ns`) após a mão sair. Isso é intencional para o Sistema 2 (VLM), mas **não** substitui o `InkEngine` para tinta interativa de baixíssima latência.
- **Folha movida/trocada:** depende da estabilidade da homografia do `PaperTracker`; se `PaperState::status` cair para `Lost`, o `PageDiffEngine` entra em `PageMoved` e não dispara falsos commits.
- **Orçamento de CPU:** retificação + normalização de iluminação + diff em `640×904` deve ficar abaixo de 2–3 ms em CPU release; pode rodar em cadência reduzida (ex: 15–30 Hz) quando o pipeline de visão rodar a 60 Hz.
