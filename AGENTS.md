# AGENTS — Constituição operacional do DrawRemake

> **Skill obrigatória:** antes de iniciar qualquer tarefa, leia e siga `.devin/skills/padrao/SKILL.md` (fluxo de build, testes e Planning Checkpoint).

Este arquivo orienta qualquer agente que trabalhe neste repositório. Leia `VISION.md` antes de alterar comportamento de produto. Em caso de conflito entre velocidade, precisão e honestidade visual, preserve primeiro a honestidade visual, depois a precisão, depois a velocidade — e registre o trade-off.

## 0. Filosofia de engenharia (estilo TinyGrad / OpenPilot)

- **Compacto de verdade:** o valor do sistema está em ser minúsculo, rápido, direto e legível — nunca em empilhar camadas, abstrações vazias, wrappers ou castelos de heurísticas frágeis.
- **Aprendizado sobre heurística:** quando um problema visual (ponta da caneta, contato `hover`/`touch`, oclusão) exige limiares manuais de cor/saturação/tamanho que quebram com iluminação ou mão diferente, **não empilhe mais heurísticas**. Resolva no modelo pequeno (< 100k parâmetros, < 400 KB ONNX, 60+ FPS em CPU) alimentado por dados reais limpos e rotulados.
- **Menos código, mais sinal:** cada arquivo, canal de saída e truque de pré-processamento precisa se pagar em métrica real em vídeo **nunca visto no treino** (`--holdout`). Se empatar ou não melhorar número real, **delete**.
- **Iteração rápida em GPU sob demanda (receita Kaggle sem `QUEUED`):** use diretamente `kaggle` CLI ou `colab` CLI (lendo logs e erros diretamente) em vez de construir infraestrutura pesada de MLOps. Ao lançar no Kaggle:
  1. Se atualizou um dataset (`kaggle datasets version`), aguarde `kaggle datasets status <owner>/<slug>` retornar `ready` **e espere ~2–3 minutos extras** para replicação interna antes de dar `kaggle kernels push` — enviar imediatamente após o upload trava o worker em `QUEUED`. No script do kernel, localize o dataset com `glob('/kaggle/input/**/train.py', recursive=True)` (o mount path varia entre containers).
  2. Especifique sempre o acelerador e o metadata completo no `kernel-metadata.json`: `"enable_gpu": true`, `"enable_internet": true`, `"keywords": ["gpu"]`, `"machine_shape": "NvidiaTeslaT4"`, e passe `--accelerator NvidiaTeslaT4` no `kaggle kernels push` — faltar `machine_shape` ou deixar `enable_internet: false` trava o kernel em `QUEUED` indefinidamente.
  3. **Reutilize sempre o mesmo slug de kernel** (`guzzbr/drawremake-tipnet-train`) em vez de criar slugs novos (`-a2`, `-b`, etc.): o Kaggle limita a **2 sessões GPU em batch simultâneas** por conta (`Maximum batch GPU session count of 2 reached`). Antes de subir, cheque `kaggle kernels status <slug>` para confirmar que não há 2 sessões presas.
  4. No `DataLoader`, limite workers a `min(4, os.cpu_count() or 2)` com `pin_memory=(device.type == 'cuda')` e `persistent_workers=True` para não travar nos 4 vCPUs do Kaggle.

## 1. Arquitetura escolhida

### Stack de produção

- **C++20** para o núcleo interativo.
- **OpenCV** para visão clássica, geometria, manipulação de imagens e primeira implementação de captura.
- **ONNX Runtime** para inferência local de modelos exportados; CPU é o caminho obrigatório, aceleradores são opcionais.
- **Dear ImGui + GLFW/OpenGL** para a shell de diagnóstico e o canvas do MVP.
- **CMake + CTest** para build e testes nativos.
- **Python 3 + PyTorch** apenas em ferramentas offline de anotação, treinamento, exportação e avaliação. Python nunca fica no caminho de tempo real.

### Decisões rejeitadas

- **Python como runtime interativo:** aceitável para experimentos, mas não oferece o controle desejado de alocação, threads, empacotamento e jitter no núcleo final.
- **Rust como núcleo inicial:** excelente para concorrência e memória, mas as bindings de OpenCV ainda são menos maduras que a API C++ usada intensivamente neste projeto.
- **MediaPipe Hands como fonte da ponta:** landmarks de mão não identificam a ponta de uma caneta e são frágeis quando a mão segura objetos ou há oclusão.
- **Heurística pura de cor/forma:** útil para bootstrap e depuração, insuficiente para canetas comuns variadas.
- **Modelo grande frame a frame:** custo de latência incompatível com 60 fps em CPU comum.

### Forma do pipeline

```text
FrameSource → PaperTracker → PenTracker → ContactClassifier → InkEngine → Renderer
                │               │               │                  │
                └───────────────┴───────────────┴──────── Telemetry ┘
```

O pipeline é orientado por timestamps e estados explícitos. O mesmo binário deve processar arquivo gravado e câmera ao vivo sem mudança nos módulos de visão.

## 2. Estrutura de diretórios alvo

```text
src/
  app/          # composição, configuração, CLI e ciclo de vida
  capture/      # FrameSource: arquivo, câmera e fontes sintéticas
  paper/        # detecção da folha, homografia e acompanhamento temporal
  tracking/     # aquisição, rastreamento e observações da caneta
  contact/      # classificação temporal de hover/touch/uncertain
  ink/          # modelo de traço, filtro adaptativo e vetorização incremental
  render/       # canvas, overlay de debug e apresentação
  platform/     # abstrações dependentes de SO; sem regras de visão aqui
  telemetry/    # timers, contadores, histogramas e exportação de métricas
tests/
  unit/         # testes determinísticos pequenos
  golden/       # comparações contra saídas esperadas
  perf/         # benchmarks de pipeline
  fixtures/     # fixtures pequenos; vídeos grandes ficam fora do git ou em LFS
tools/
  record/       # captura de vídeos de teste e metadados
  annotate/     # rotulação de ponta, visibilidade e eventos de contato
  train/        # treinamento/exportação ONNX; nunca código de produção
  evaluate/     # relatórios offline de erro, contato e latência
models/         # modelos ONNX versionados ou manifestos para artefatos externos
data/           # layout/documentação de datasets; dados grandes não vão no git
docs/adr/       # decisões de arquitetura quando uma decisão nova for tomada
```

## 3. Contratos dos módulos

Os módulos são profundos: interfaces pequenas, implementação complexa escondida. Não exponha `cv::Mat`, tensores ONNX ou tipos de UI como parte dos contratos centrais.

| Módulo | Entrada essencial | Saída essencial | Responsabilidade |
| --- | --- | --- | --- |
| `FrameSource` | configuração da fonte | `FramePacket` | produzir frames timestamped sem reordenar nem acumular fila |
| `PaperTracker` | `FramePacket` | `PaperState` | estimar quad, homografia, confiança e estabilidade da folha |
| `PenTracker` | `FramePacket`, `PaperState` | `PenObservation` | localizar ponta/eixo, visibilidade, qualidade e estado de tracking |
| `ContactClassifier` | janela temporal de frames/observações | `ContactState` | inferir probabilidade de contato e emitir transições com histerese |
| `InkEngine` | amostras timestamped de posição/contato | eventos e segmentos de traço | transformar observações em tinta sem inventar dados |
| `Renderer` | snapshot imutável do modelo | pixels na tela | apresentar tinta, hover, confiança e diagnóstico |
| `Telemetry` | eventos de tempo/contagem | relatórios e overlay | medir sem alterar significativamente o sistema observado |

### Formatos e unidades

- `FramePacket`: índice de sequência, timestamp monotônico em nanossegundos, dimensões, formato de pixel e buffer não proprietário.
- Coordenadas de imagem: pixels em `float`, origem no canto superior esquerdo.
- Coordenadas de papel: coordenadas normalizadas `[0, 1]` são o contrato portátil, com origem no canto superior esquerdo da folha retificada, `x` para a direita e `y` para baixo. Quando o tamanho físico da folha for conhecido, `PaperState` também fornece coordenadas em milímetros; métricas de erro em mm exigem essa dimensão conhecida.
- Confianças e probabilidades: intervalo `[0, 1]`; nunca use valor mágico como `-1` para incerteza — use estado explícito.
- Estado de tracking: `lost`, `acquiring`, `tracking`, `coasting`, `occluded`.
- Estado de contato: `hover`, `touch`, `uncertain`.
- Toda saída offline relevante é JSONL determinística: uma linha por frame/amostra, com timestamps, coordenadas, estados, confianças e tempos por estágio.
- JSON não representa `NaN`/`inf`. Campos numéricos não finitos saem como `null` (`src/core/json_value.hpp`); um homografia degenerada nunca deve corromper a linha inteira.
- Identidade de canto da folha é temporal, não heurística: `orderQuadCorners` (`src/core/corner_ordering.hpp`) ancora a ordem no frame anterior. Um caderno girado 30–45° não pode trocar TL/TR/BR/BL em silêncio.

## 4. Concorrência e regras de tempo real

### Threads

1. **Capture thread:** apenas destrava fila do driver, timestampa e publica o frame mais recente.
2. **Vision thread:** executa papel, tracking, contato e emissão de amostras em ordem temporal.
3. **Render/UI thread:** consome snapshots e nunca bloqueia a thread de visão.
4. **Workers offline:** gravação, exportação, logging detalhado e I/O ficam fora das threads acima.

### Regras estritas

- Filas bounded com capacidade pequena; em atraso, descartar frame antigo e contar o descarte. Fila crescente é bug de latência, não robustez.
- Nenhuma operação de I/O, alocação de modelo, carregamento ONNX ou logging textual síncrono no caminho por frame.
- Pré-alocar buffers, tensores e pools durante inicialização/warmup. Crescimento dinâmico após warmup precisa de justificativa e teste de memória.
- A thread de captura não espera visão nem UI. A visão não espera renderização.
- Não usar sleeps artificiais para esconder atraso; a taxa é governada pela fonte de frames.
- Toda inferência recebe timestamp do frame original. Inferência atrasada não pode ser reapresentada como se fosse atual.
- O modo arquivo pode processar mais devagar que tempo real para depuração, mas deve preservar timestamps e permitir modo `realtime` para avaliação fiel.

### Orçamento por frame no setup de referência

Valores medidos em build `release`, 1280×720 a 60 fps, CPU-only:

| Estágio | p95 máximo |
| --- | ---: |
| handoff da captura/pré-processamento mínimo | 0,5 ms |
| folha/homografia | 1,5 ms |
| aquisição/rastreamento da caneta | 4,0 ms |
| classificação de contato | 1,0 ms |
| emissão de tinta/filtro | 0,5 ms |
| **total de visão** | **8,0 ms** |
| renderização, excluindo vsync | 3,0 ms |

O p99 total de visão deve ficar abaixo de 12 ms. O report de `drawremake_perf` tem de conter todos os estágios acima; estágio sem instrumentação é dívida declarada, não orçamento cumprido. Se um estágio estourar o orçamento, otimize o estágio ou reduza explicitamente o modo de operação; não compense descartando medições.

Meta adicional: RAM estável abaixo de 300 MB no MVP de referência e uso sustentado de no máximo 2 núcleos físicos em CPU comum. Estas são metas de engenharia; o requisito obrigatório é ausência de crescimento não explicado durante 10 minutos.

## 5. Modelos e abordagem computacional

### Folha

Use visão clássica e geometria projetiva como base: bordas/contornos/linhas, RANSAC quando necessário e homografia para mapear imagem ↔ plano da folha. Atualize a homografia temporalmente com verificação de confiança; não recalcule do zero sem motivo a cada frame. Correção manual de cantos é um recurso de calibração, não uma falha de design. Meça erro de distorção de lente e de não-planaridade da folha; correção completa de intrínsecos é um perfil opcional da câmera, nunca um pré-requisito silencioso para o fluxo comum.

### Caneta

A fonte primária é um **keypoint model pequeno e específico**, treinado com dados do produto:

- ROI em torno da posição prevista, tipicamente 96–160 px;
- keypoints no mínimo para ponta e um segundo ponto do eixo da caneta;
- saída com visibilidade/confiança e coordenadas subpixel;
- decodificação estilo SimCC ou heatmap leve, escolhida por benchmark de precisão/latência;
- exportação para ONNX e inferência em CPU por padrão.

O rastreador é temporal: filtro de Kalman/alpha-beta-gama para previsão, ROI adaptativa, refinamento geométrico e detector de reaquisição em cadência menor ou sob demanda. Não execute um detector pesado full-frame a cada frame sem medir custo.

### Contato

Contato é um problema temporal e probabilístico. Combine no mínimo:

- geometria/altura inferida da pose da caneta em visão oblíqua;
- microcinemática: desaceleração, tremor e continuidade no plano;
- proximidade/fusão de sombra quando a sombra existir;
- evidência de tinta recém-depositada como confirmação atrasada.

Use histerese ou modelo de estados temporal (HMM, pequena rede temporal ou equivalente) para evitar oscilação. A tinta física nunca pode ser a única evidência para iniciar um traço, pois isso criaria atraso e impediria hover/click imediato.

### Suavização

Use filtro adaptativo de baixa latência, como One Euro, com parâmetros validados por jitter e atraso. Splines e suavizações retroativas podem melhorar a versão final de um segmento, mas o traço interativo inicial precisa aparecer sem esperar futuro.

## 6. Estratégia de testes e validação

### Ordem obrigatória

1. **Testes sintéticos/unitários:** homografia, filtros, máquina de estados, geometria e serialização.
2. **Replay de fixtures gravados:** valide o pipeline inteiro sem depender de câmera.
3. **Benchmark offline em release:** meça performance e descartes antes de testar ao vivo.
4. **Câmera ao vivo:** somente depois que os três passos anteriores passarem.

No WSL, `/dev/video*` pode não existir. Isso é limitação do ambiente, não do pipeline; o caminho canônico de desenvolvimento é replay de arquivo. Não crie configuração de projeto para consertar a máquina.

### Tipos de teste

- **Unit:** funções puras de geometria, filtros, histerese, homografia e estado.
- **Golden:** vídeo/fixture curto produz JSONL e overlays comparáveis a uma saída de referência.
- **Fault injection:** blur, ruído, sombra, exposição variável, oclusão artificial, perda de frames e deslocamento leve da folha.
- **Performance:** `drawremake_perf` executa fixtures em release e reporta p50/p95/p99 por estágio (capture, paper, tracking, contact, ink, render, total), FPS efetivo derivado dos timestamps de mídia, frames inválidos, RSS inicial e final. `tests/perf/perf_cli_test.py` falha o CI quando um p95 estoura o orçamento da seção 4. Inferências por segundo, descarte de fila e growth de memória em sessão longa ainda não são medidos; declarar isso em vez de assumir.
- **Replay:** `drawremake_replay` é determinístico: mesma entrada + mesma configuração + mesma seed → mesma saída estrutural, salvo timing explicitamente excluído da comparação.

### Métricas mínimas por relatório

- erro de cantos da folha em pixels e erro planar resultante em mm;
- erro da ponta em mm: mediano, p90, p95, p99 e jitter parado;
- taxa de perda/reaquisição e tempo de recuperação após oclusão;
- precisão, recall e F1 de contato;
- atraso de início/fim de contato em frames e ms;
- falsos contatos por minuto e comprimento de traços fantasma;
- FPS efetivo, descartes, tempo por estágio, memória e latência interna total.

### Dataset e ground truth

- Anote posição da ponta, visibilidade e eventos de contato no nível de frame.
- Separe treino/validação/teste por sessão, caneta, usuário e iluminação. Divisão aleatória de frames vizinhos contamina o teste.
- A revisão de rótulos é feita pela IA (visão computacional), frame a frame. Não pedir revisão humana nem nova gravação como condição para treino ou promoção; a equipe é pequena e os rótulos por IA são aceitos.
- Nunca ajuste hiperparâmetros no conjunto de teste.
- Registre versão do dataset, versão do modelo, hash ONNX e métricas antes/depois em toda mudança de modelo.
- Dados grandes ficam fora do git ou em Git LFS/manifesto; não commitar vídeos pesados nem checkpoints brutos.

## 7. Regras de código

- C++20 moderno, warnings rigorosos como erros, sanitizers em builds de depuração e análise estática quando disponível.
- Núcleo determinístico: tempo e fontes de aleatoriedade são injetados pelas bordas do sistema.
- Erros esperados no hot path viram estados/métricas; exceções ficam reservadas para falhas de inicialização ou invariantes realmente violados.
- Mantenha adaptadores de hardware e SO pequenos; regras de visão não pertencem a `platform/`.
- Toda dependência precisa estar pinned e ter licença compatível. Nova dependência exige justificativa no PR e, se for arquitetural, ADR.
- Nenhum segredo, token, endpoint privado ou dado pessoal no repositório.
- Ferramentas Python devem ter dependências pinadas e testes para lógica de dataset/exportação; notebooks não são fonte de verdade de produção.

## 8. Fluxo iterativo de implementação

Ataque o projeto nesta ordem, sempre mantendo um tracer bullet de ponta a ponta:

1. scaffold CMake, replay de vídeo, telemetria e JSONL;
2. calibração da folha com homografia e correção manual;
3. baseline de rastreamento com aquisição assistida e tracker temporal simples;
4. canvas de tinta e visualização de hover/incerteza;
5. ferramenta de anotação e coleta do primeiro corpus;
6. classificador de contato avaliado quantitativamente;
7. modelo ONNX de keypoints e reaquisição automática;
8. endurecimento de performance, oclusão e iluminação.

Cada etapa termina com fixture + métrica + relatório. Não avance para polimento visual enquanto contato/tracking não tiverem números confiáveis.

## 9. Commits, PRs e documentação

- Use Conventional Commits: `feat(scope): ...`, `fix(scope): ...`, `perf(scope): ...`, `test(scope): ...`, `refactor(scope): ...`, `docs(scope): ...`, `chore(scope): ...`.
- Explique o porquê no corpo quando o diff não bastar.
- Commits pequenos e reversíveis; não misture refatoração estrutural com mudança de comportamento.
- Mudanças de performance incluem benchmark antes/depois.
- Mudanças de modelo incluem hash do modelo, dataset/versão e delta de métricas.
- Não commitar fixtures grandes, vídeos, datasets ou checkpoints fora do mecanismo definido para artefatos.
- Atualize `VISION.md`, este `AGENTS.md` ou ADRs quando uma decisão de produto/arquitetura mudar; código não deve ser a única fonte dessas decisões.
- Não force push, rewrite de história ou deleção de branches sem autorização explícita do usuário.

## 10. Definição de pronto

Uma tarefa só está pronta quando:

1. o comportamento pedido está implementado no escopo combinado;
2. testes relevantes passam e novos caminhos têm cobertura proporcional ao risco;
3. o orçamento de frame foi medido quando a mudança toca o pipeline;
4. saídas offline são reproduzíveis e métricas não foram omitidas;
5. documentação de decisão foi atualizada quando o contrato ou trade-off mudou;
6. limitações conhecidas foram declaradas em vez de escondidas.
