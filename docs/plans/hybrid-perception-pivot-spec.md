> **INSTRUÇÃO TEMPORÁRIA (SPEC ATIVO):** Este documento é um plano/spec de execução temporário. **DELETE ESTE ARQUIVO** (`git rm docs/plans/hybrid-perception-pivot-spec.md`) assim que todos os itens da checklist final estiverem concluídos e validados.

# Spec — Pivot Técnico: Motor Híbrido de Percepção (Sinal + Geometria + Tinta Persistente + Micro-Modelos)

## 1. Evidência Experimental que Motiva o Pivot

Todos os números abaixo foram medidos no holdout limpo `WIN_20261205_21_05_33_Pro.mp4` (`61` frames visíveis: `17 touch`, `44 hover`, `17` ausentes/ocluídos; `1.908` frames no vídeo completo) com `min_score = 0.50` alinhado ao runtime C++:

| Experimento | Configuração | `raw <= 15 px` | Mediana | `usable @ 0.50` | Contato F1 | Conclusão comprovada |
|---|---|---:|---:|---:|---:|---|
| **A (Baseline P2)** | `TipNet` 28,9k params, full-frame 1/8 (`SCALE=0.5`, `STRIDE=4`) | 47/61 (77,0%) | 4,77 px | 14/61 (23,0%) | 0,688 | Localização razoável em argmax, mas baixa confiança utilizável no runtime |
| **C (ROI nativa 1:1)** | `TipNet` treinado do zero em `256×256` (`SCALE=1.0`, 4k passos) | **54/61 (88,5%)** | **3,62 px** | **0/61 (0,0%)** | 0,581 | Resolução 1:1 melhora localização (+11,5 pp), mas 4.096 células negativas esmagam a confiança |
| **E (Oráculo de ponta)** | Coordenada GT perfeita da ponta → cabeça de contato P2 | — | — | — | **0,593** (`TP=8 FN=9`) | **Prova central:** mesmo com ponta 100% exata, 1 frame RGB isolado não resolve contato |
| **F (Oráculo na folha)** | Coordenada GT verificada na região da folha | **61/61 (100%)** | — | — | — | Geometria da região da folha está íntegra |
| **Replay CPU (cantos fixos)** | Pipeline completo em `1.908` frames | — | — | — | — | **95,1 FPS** e **274 MB RAM** (dentro do orçamento de `60+ FPS` e `< 300 MB`) |

### Lições negativas já comprovadas (não repetir)
1. **Aumentar largura da CNN (`width=128`, 184k params, 723 KB):** derrubou CPU para `42,9 FPS` (quebrou orçamento) e piorou localização (`64,1%`).
2. **Misturar pena larga macro de caligrafia (`redrabbit`, `ruben_fraktur`) no treino de ponta fina:** derrubou localização para `12,8%`.
3. **Diff de pixels ingênuo (`PageDiffEngine` deletado em `0b5aad1`):** gerou `1.009` falsos commits por sombra da mão parada sobre o papel. Tinta persistente **só é válida após a mão/caneta sair da região**.

---

## 2. Arquitetura Alvo: 3 Linhas Concorrentes no Mesmo Harness

Em vez de depender exclusivamente de re-treinar uma única CNN, o sistema passa a tratar o `TipNet` como **um componente substituível** dentro de um motor matemático em C++20, avaliado por **três linhas concorrentes** medidas exatamente na mesma régua:

```text
                        ┌─ Linha A (Neural): TipNet ROI 1:1 + presença separada / SimCC
FramePacket ─ Paper ────┼─ Linha B (Matemática): Gradientes (Gx, Gy, Gt) + Lucas-Kanade + geometria da caneta
                        └─ Linha C (Física): Tinta persistente pós-saída da mão (confirmação/reconstrução)
                                                   │
                                                   ▼
                                    Fusão Temporal + Micro-Modelo (< 500 params)
                                                   │
                                                   ▼
                                      InkEngine → StrokeCommitTrigger
```

### Linha A — Neural (Controle congelado + evolução opcional)
- **Estado imediato:** congelar [models/tipnet.onnx](file:///home/lucas_coimbra/other-projects/draw-remake/models/tipnet.onnx) (P2) como referência.
- **Evolução futura (só se necessário após B e C):** separar presença binária da coordenada (softmax 2D / SimCC em ROI nativa `128×128`), eliminando o colapso de score observado no Exp C.

### Linha B — Motor Matemático de Rastreamento (`src/tracking/`)
- **Entrada:** ROI local ao redor da posição prevista $p_{t-1}$ (sem processar full-frame a cada frame).
- **Camada 1 (Sinal):** calcular $G_x = \partial I / \partial x$, $G_y = \partial I / \partial y$, $G_t = \partial I / \partial t$ apenas na ROI.
- **Camada 2 (Geometria da caneta):** estimar eixo principal da caneta (tensor de estrutura / bordas paralelas convergentes) + ponta como extremidade do eixo, mantendo continuidade mesmo sob oclusão parcial.
- **Camada 3 (Otimização temporal):** fluxo óptico (Lucas-Kanade piramidal na ROI) + filtro preditivo minimizando:
  $$E(p) = \lambda_1 E_{\text{imagem}}(p) + \lambda_2 E_{\text{geometria}}(p) + \lambda_3 E_{\text{movimento}}(p)$$
- **Orçamento:** $\le 4,0\text{ ms}$ p95 por frame em CPU (`AGENTS.md §4`).

### Linha C — Reconstrução Física por Tinta Persistente (`src/ink/` + `src/contact/`)
- **Princípio:** o papel retificado funciona como memória física.
- **Regra anti-sombra (lição do `PageDiffEngine`):** nunca comparar o frame enquanto a caneta/mão está na ROI. Registrar a trajetória provável da ponta; quando a mão/caneta sair da região (sinal já disponível no [stroke_commit_trigger.hpp](file:///home/lucas_coimbra/other-projects/draw-remake/src/ink/stroke_commit_trigger.hpp)), comparar o recorte retificado antes/depois para confirmar pixels de tinta persistente compatíveis com a trajetória.
- **Limitação explícita (`AGENTS.md §5`):** tinta persistente é **confirmação e correção atrasada**, nunca a única evidência para iniciar traço interativo.

### Contato — Micro-Modelo sobre Features Físicas (< 500 parâmetros)
- Em vez de inferir contato direto de pixels em 1 frame (provado insuficiente no Exp E: `F1 = 0,593`), extrair vetor compacto de features sobre janela temporal de $W = 5$ frames:
  1. $f_1$: magnitude do gradiente na ponta;
  2. $f_2$: contraste local ponta/papel;
  3. $f_3$: variação de orientação do eixo da caneta;
  4. $f_4, f_5$: velocidade e aceleração da ponta no plano do papel;
  5. $f_6$: distância aparente ponta–sombra;
  6. $f_7$: evidência atrasada de tinta nova;
  7. $f_8$: persistência temporal da visibilidade.
- **Classificador inicial:** regressão logística / HMM com histerese explícita (`hover` / `touch` / `uncertain`). Só subir para micro-MLP em C++ (< 500 parâmetros) se a regressão logística saturar com evidência medida.

---

## 3. Metas de Engenharia e Métricas Obrigatórias

| Métrica | Meta | Observação |
|---|---|---|
| Erro mediano da ponta no papel | $\le 1\text{ mm}$ | Exige calibração física da folha |
| Erro P95 da ponta | $\le 2\text{ mm}$ | — |
| F1 de contato | $\ge 0,95$ | Reportar também log-loss/AUC e `uncertain` |
| F1 de reconstrução da tinta | Medido por sessão | Fidelidade física do traço confirmado |
| Recuperação após perda/oclusão | $\le 100\text{ ms}$ | — |
| FPS em CPU (`release`, 720p) | $\ge 60\text{ FPS}$ | Visão total p95 $\le 8,0\text{ ms}$ |
| Memória RAM estável | $\le 300\text{ MB}$ | Sem crescimento em 10 min |

---

## 4. Plano de Execução Sequencial (Checklist)

- [ ] **Etapa 1 — Fechar `PaperTracker` (baixo esforço):**
  - Corrigir a guarda `consecutive_detections_ >= config_.consecutive_detections_required` no bloco `trackQuadEdges` de [src/paper/paper_tracker.cpp](file:///home/lucas_coimbra/other-projects/draw-remake/src/paper/paper_tracker.cpp).
  - Validar `62/62` CTest passando (`replay_cli_golden` verde) e commitar em separado.
- [ ] **Etapa 2 — Congelar `TipNet` atual:**
  - Manter [models/tipnet.onnx](file:///home/lucas_coimbra/other-projects/draw-remake/models/tipnet.onnx) congelado como baseline da Linha A; não rodar novos treinos cegos.
- [x] **Etapa 3 — Protótipo Linha B (Gradientes + Lucas-Kanade + Geometria):**
  - Protótipo mínimo em C++20 e harness multi-seed implementados; seleção de variantes feita no vídeo denso `WIN_20261205_19_22_38_Pro.mp4` e confirmação em `WIN_20261205_21_05_33_Pro.mp4`. Resultado: **não promover para produção no estado atual** — ver [ADR 0005](../adr/0005-linha-b-gradientes-lucas-kanade.md).
- [x] **Etapa 4 — Protótipo Linha C (Tinta Persistente Pós-Saída da Mão):**
  - Medição offline antes/depois em patches retificados com controle pareado pré-escrita. Resultado: **diff simples rejeitado**, porque o controle sem tinta tem sinal comparável ou maior que o positivo — ver [ADR 0006](../adr/0006-tinta-persistente-simples.md). Não houve evidência para acoplar essa heurística ao `StrokeCommitTrigger`.
- [ ] **Etapa 5 — Micro-Modelo de Contato Temporal:**
  - Extrair o vetor de 8 features em janela de 5 frames sobre os dados anotados, treinar regressão logística/HMM offline e medir F1 + AUC no holdout com ponta oráculo (comparar diretamente contra o `0,593` do Exp E).
- [ ] **Etapa 6 — Comparação das 3 Linhas e Decisão de Arquitetura:**
  - Comparar Linhas A, B e C na mesma tabela de métricas (erro, contato, tinta, FPS, RAM), registrar a decisão em `docs/adr/` e **deletar este spec** (`git rm docs/plans/hybrid-perception-pivot-spec.md`).
