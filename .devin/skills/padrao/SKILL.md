---
name: padrao
description: Fluxo obrigatório de build, testes e Planning Checkpoint para o DrawRemake
---

# Playbook — DrawRemake

Guia operacional para agentes trabalhando neste repositório. Complementa (não substitui) `AGENTS.md` e `VISION.md` — leia os dois antes de qualquer mudança de comportamento de produto.

## 1. Contexto da Stack

- **Linguagem principal:** C++20 (warnings rigorosos como erro: `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror`).
- **Build:** CMake ≥ 3.22 + Ninja (CI usa `ubuntu-24.04`, `cmake=3.28.3`, `ninja`, `libopencv-dev`, `libgtest-dev`).
- **Visão computacional:** OpenCV 4.6+ (`core imgproc videoio imgcodecs calib3d`).
- **Inferência:** ONNX Runtime 1.32.0, CPU-only, opt-in via `-DDRAWREMAKE_ONNXRUNTIME_ROOT=<path>` (habilita `DRAWREMAKE_HAS_ONNX`, `drawremake_onnx_smoke` e teste `onnx_models_smoke`).
- **Testes C++:** GoogleTest via `gtest_discover_tests`.
- **Testes Python/golden:** scripts `tests/golden/*.py` e `tests/unit/*.py` executados como `add_test` com `Python3::Interpreter` — sem pytest, sem dependências de terceiros (stdlib + ferramentas do repo).
- **Ferramentas offline:** Python 3 + PyTorch/ONNX em `tools/` (`train`, `annotate`, `evaluate`, `ci`), com `requirements.txt` pinados por ferramenta. Python nunca vai para o runtime.
- **CI:** `.github/workflows/ci.yml` — build Release + `ctest`, smoke dos modelos ONNX e `validate_models.py`.

### Arquitetura

Pipeline modular em `src/` com contratos pequenos (tipos próprios em `core/geometry.hpp`, `core/frame.hpp` — `cv::Mat` não vaza para contratos):

```
FrameSource → PaperTracker → PenTracker → ContactClassifier → InkEngine → Renderer
                  │               │               │                  │
                  └───────────────┴───────────────┴──────── Telemetry ┘
```

- `src/app/` — composição: `replay_main.cpp` (CLI `drawremake_replay`), `perf_main.cpp` (`drawremake_perf`), `onnx_smoke_main.cpp`.
- `src/capture/`, `src/paper/`, `src/tracking/`, `src/contact/`, `src/ink/`, `src/render/`, `src/telemetry/` — um `.hpp` + um `.cpp` por módulo; headers em `src/`, includes como `"core/homography.hpp"`.
- `models/` — manifestos JSON + ONNX versionados; `tools/ci/validate_models.py` valida integridade.
- `docs/adr/` — ADRs numerados para decisões de arquitetura.
- `data/` — datasets fora do git (só `data/annotations/*.jsonl` pequenos são versionados).

**Invariantes críticas:** filas bounded com descarte contado; zero I/O ou alloc no hot path; timestamps monotônicos injetados pelas bordas; coordenadas de papel normalizadas `[0,1]`; probabilidades em `[0,1]` (nunca `-1` para incerteza); estados explícitos (`lost/acquiring/tracking/coasting/occluded`, `hover/touch/uncertain`); saída offline JSONL determinística.

## 2. Procedure (Passo a passo)

### Arquivos-espelho de estilo

Use como referência de estilo/estrutura ao escrever código novo:

- **`src/core/homography.cpp` + `src/core/homography.hpp`** — módulo C++ idiomático: namespace `drawremake`, `std::optional` para falhas esperadas, `std::array`/tipos próprios (sem `cv::Mat` no contrato), helpers em `namespace {}`, casts explícitos `static_cast`, comentários `// namespace` de fechamento.
- **`tests/unit/test_homography.cpp`** — teste GTest: `TEST(SuiteName, DescriptiveName)`, `ASSERT_TRUE`/`EXPECT_NEAR`, helpers locais, casos de borda (geometria degenerada) sempre cobertos.

### Fluxo obrigatório

1. **Leia `AGENTS.md` e `VISION.md`** antes de alterar comportamento. Em conflito velocidade × precisão × honestidade visual: honestidade > precisão > velocidade, e registre o trade-off.
2. **Planning Checkpoint (obrigatório):** antes de editar qualquer arquivo, liste explicitamente os arquivos que serão criados/modificados, o que muda em cada um e por quê — e **aguarde aprovação humana**. Não pule esta etapa.
3. **Worktree + branch (regra global):** nunca commite na branch padrão. `git fetch origin` → `git worktree add ../worktrees/draw-remake-<slug> -b <slug> origin/<default>` → trabalhe lá → push + `gh pr create`.
4. **Implemente** seguindo os contratos dos módulos (tabela em AGENTS.md §3) e C++20 moderno.
5. **Testes:** toda feature/bug fix tem teste de regressão. Adicione `.cpp` em `tests/unit/` e registre-o em `tests/CMakeLists.txt` (lista explícita de fontes — não há glob). Para lógica Python em `tools/`, adicione teste em `tests/unit/` ou `tests/golden/` e registre com `add_test` em `tests/CMakeLists.txt`.
6. **Build + teste (comandos reais):**

```bash
# Configurar (uma vez por build dir)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
# Com ONNX (opcional, requer runtime instalado):
python3 tools/ci/install_onnxruntime.py --dest /tmp/onnxruntime-1.32.0
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDRAWREMAKE_ONNXRUNTIME_ROOT=/tmp/onnxruntime-1.32.0

# Build
cmake --build build --parallel

# Testes (todos, incluindo golden Python)
ctest --test-dir build --output-on-failure

# Binários úteis
build/src/drawremake_replay --help
build/src/drawremake_perf --frames 3
LD_LIBRARY_PATH=/tmp/onnxruntime-1.32.0/lib build/src/drawremake_perf --frames 3 --pen-model models/tipnet.onnx
```

Não existe linter separado configurado; o "lint" é `-Werror` no build + `validate_models.py`:

```bash
python3 tools/ci/validate_models.py models
python3 tools/ci/smoke_onnx_models.py --exe build/src/drawremake_onnx_smoke --root models  # requer ONNX build
```

7. **Medição:** se a mudança toca o pipeline de visão, meça o orçamento de frame (p95 por estágio, meta total visão ≤ 8 ms, p99 < 12 ms a 1280×720/60fps CPU-only) com `drawremake_perf` e inclua antes/depois no PR.
8. **Commit/PR:** Conventional Commits (`feat(scope):`, `fix(scope):`, `test(scope):`...). Evidência obrigatória no corpo do PR: comando exato, exit code e trecho da saída. PR pequeno e reversível — refactor grande vira PRs separados.

## 3. Specifications (Critérios de Pronto)

Antes de abrir o PR, tudo abaixo deve passar **sem erros**:

- [ ] `cmake --build build --parallel` — build Release limpo, zero warnings (`-Werror` ativo).
- [ ] `ctest --test-dir build --output-on-failure` — 100% dos testes (unitários GTest + golden/perf Python + `model_manifest_integrity`).
- [ ] `python3 tools/ci/validate_models.py models` — OK (obrigatório se tocou `models/`).
- [ ] Se build com ONNX: `smoke_onnx_models.py` passa para todo `.onnx` em `models/`.
- [ ] Se tocou pipeline: benchmark `drawremake_perf` medido, orçamento de frame respeitado ou desvio justificado no PR.
- [ ] Novo `.cpp` registrado em `src/CMakeLists.txt`; novo teste registrado em `tests/CMakeLists.txt`.
- [ ] Saídas offline determinísticas (replay: mesma entrada + config + seed → mesma saída estrutural).
- [ ] `VISION.md`/`AGENTS.md`/ADR atualizado se contrato ou trade-off mudou.
- [ ] Nenhum arquivo grande, dataset ou checkpoint commitado; nenhum segredo no diff.
- [ ] Limitações conhecidas declaradas no PR, não escondidas.

## 4. Advice & Tips

- **Sem dependências de runtime:** o núcleo C++ só precisa de OpenCV + GTest no sistema. Não há `package.json`, venv global ou banco de dados — nada a instalar para o build base.
- **Python tools:** cada ferramenta tem venv próprio e `requirements.txt` pinado. Para treino: `python3 -m venv .venv-train && .venv-train/bin/pip install -r tools/train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu` (CPU-only). Para anotação GUI: `.venv-annotate` com `tools/annotate/requirements.txt`. Ambos já estão no `.gitignore`.
- **ONNX Runtime:** instale via `python3 tools/ci/install_onnxruntime.py --dest <dir>` e aponte `DRAWREMAKE_ONNXRUNTIME_ROOT`. Em runtime, exporte `LD_LIBRARY_PATH=<dir>/lib` para `ctest`/binários. Sem isso, o build funciona normalmente — ONNX é opt-in.
- **Dados de teste:** replay de arquivo é o caminho canônico (WSL pode não ter `/dev/video*`). Fixtures grandes ficam em `data/raw/`, `data/cache/`, `tests/fixtures/large/` — todos ignorados pelo git; só `data/annotations/*.jsonl` pequenos são versionados.
- **Determinismo:** tempo e aleatoriedade são injetados nas bordas; nunca use `std::random_device`/`clock` direto no núcleo. Em testes Python use caminhos via `--workdir` como os `add_test` existentes.
- **Build dirs:** use `build/` (ignorado). Builds de depuração/sanitizers: configure outro dir com `-DCMAKE_BUILD_TYPE=Debug`.
- **Kaggle/treino:** receita detalhada em `AGENTS.md` §0 — reutilize o slug `guzzbr/drawremake-tipnet-train`, verifique `kaggle kernels status` antes de push (máx. 2 sessões GPU), `machine_shape: NvidiaTeslaT4` obrigatório no metadata.

## 5. Forbidden Actions

- **Não commite direto em `main`/`master`** e não faça push sem abrir PR via worktree+branch (regra global).
- **Não altere sem permissão:** `LICENSE`, `.github/workflows/ci.yml` (políticas de segurança/CI), `models/*.onnx` e manifestos (só via pipeline de treino/publicação documentado), `data/annotations/*.jsonl` existentes (ground truth — correções passam por revisão), `docs/adr/*` aceitos (ADR novo sim, reescrever não).
- **Não introduza:** dependências sem justificativa no PR e ADR se arquitetural; `cv::Mat`/ONNX/ImGui nos contratos centrais; sleeps para esconder latência; I/O, alloc ou logging síncrono no hot path; filas unbounded; `-1`/valor mágico para incerteza.
- **Não commite:** vídeos, datasets, checkpoints brutos, `*.jsonl`/`*.log` de runtime, fixtures grandes, segredos/tokens/endpoints privados.
- **Não faça:** force push, rewrite de história, deleção de branches ou `git worktree remove` com commits não mergeados — sempre com autorização explícita.
- **Não ajuste hiperparâmetros no conjunto de teste** e não divida treino/validação por frames vizinhos aleatórios (contaminação — dividir por sessão/caneta/usuário/iluminação).
- **Não peça revisão humana de rótulos nem nova gravação** como condição para treino — rótulos por IA são o fluxo aceito (AGENTS.md §6).
