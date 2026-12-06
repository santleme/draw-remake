# ADR 0003 — Ponta: modelo de heatmap em ONNX Runtime, sem regras por tipo de instrumento

Data: 2026-12-05. Status: experimental (poucos vídeos, avaliação por holdout de gravação).

## Decisão

Um modelo convolucional pequeno (28.875 parâmetros) aprende "onde está a ponta que escreve" a
partir de recortes reais anotados e de instrumentos sintéticos variados. Não há classificação
caneta/lápis nem regra de cor. Entrada em meia resolução, saída heatmap + offset (stride 4).
Sem evidência no frame atual (score < 0,5, limiar fixado antes do teste) o estado é `lost`,
sem posição publicada e sem extrapolação.

ONNX Runtime 1.32.0 (MIT), pacote NuGet `Microsoft.ML.OnnxRuntime`, sha256 do `.nupkg`
`a9150bc2992cbbb6722070da9910e1ffa989a8bfc67bdd5bb8e745ca755641db`. Fica fora do repositório;
habilitado por `-DDRAWREMAKE_ONNXRUNTIME_ROOT=<raiz com include/ e lib/>`.

## Reprodução

    python3 -m venv .venv
    .venv/bin/pip install -r tools/train/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    .venv/bin/python tools/train/train.py \
        --clip data/raw/<videoA.mp4> data/annotations/<videoA>.jsonl \
        --clip data/raw/<videoB.mp4> data/annotations/<videoB>.jsonl

Cada gravação é um clip com splits, região e negativos no próprio meta do `.jsonl`. Para medir
generalização em gravação nunca vista, repita `--clip` para ela e passe `--holdout <nome-do-arquivo>`;
basenames de vídeo precisam ser únicos entre os clips.

Hashes do modelo e das anotações, splits e métricas: `models/tipnet.json`.

## Medição no pipeline C++ (limiar 0,5; acerto = até 15 px em 1920×1080)

| bloco (frames) | ponta visível | declarada | acertos | erro mediano |
| --- | ---: | ---: | ---: | ---: |
| treino (0–465) | 38 | 35 | 34 | 3,3 px |
| ajuste (466–590) | 11 | 8 | 8 | 2,0 px |
| teste (900–1055) | 19 | 16 | 16 | 3,5 px |

Baseline clássico: 0 de 13 acertos na primeira amostra. Em 6 frames anotados sem ponta
visível, 2 receberam posição falsa. Tempo total de visão sem contato: p95 2,9 ms (1080p, 2 threads).

## Limitações

- Um vídeo, uma caneta, uma pessoa. O bloco de teste é outro trecho da mesma sessão: não mede
  generalização para outra caneta, lápis, luz ou mesa.
- Anotações de agente, sem revisão humana.
- Falsos positivos observados fora da escrita (sombra de mão, corpo de caneta deitada).
- Só a ponta: o segundo ponto do eixo previsto no AGENTS.md não é estimado.
- Contato/pairar não foi treinado nem validado; a tinta gerada depende de heurística anterior.
- ORT aloca internamente e o tamanho de entrada varia entre busca e ROI; pré-alocação não auditada.
