# latent_replica

Experimentos para reducir alucinaciones de **Qwen3-8B** en tareas con contexto (RAG / grounding) mediante DPO, evaluados en **FACTS Grounding** con Claude como juez.

Hay dos variantes de cómo se construyen los pares de preferencia:

- **v1 — DPO guiado por probe latente.** Un probe lineal sobre las activaciones de la capa 24 (entrenado en RAGTruth) puntúa el riesgo de alucinación de varias respuestas muestreadas; el par DPO es (menor riesgo, mayor riesgo).
- **v2 — DPO con pares de edición mínima.** El modelo base responde sobre documentos de GovReport; Claude juzga cada respuesta y, si no está fundamentada, la corrige con la edición mínima. El par DPO es (respuesta corregida, respuesta original).

## Resultados

FACTS Grounding público, primeras 100 preguntas, juez `claude-opus-5-5`, prompt de sistema estilo FACTS (scripts `05_eval_v2.py`, `05d`, `08`, `09`).

| Modelo | Grounding | Eligibility | Score final (eligible ∧ grounded) |
|---|---|---|---|
| Qwen3-8B base | 52% | 88% | 49% |
| DPO v1 (probe) | 52% | — | — |
| **DPO v2 (edición mínima)** | **68%** | 83% | **59%** |

Comparación pareada contra el base (mismas 100 preguntas, test de McNemar exacto):

- **Grounding, v2:** arregla 22 y rompe 6 (p ≈ 0.004).
- **Grounding, v1:** arregla 7 y rompe 7 (p = 1.0), es decir, sin efecto.
- **Score final, v2:** arregla 20 y rompe 10 (p ≈ 0.10).

Cosas a tener en cuenta:

- Las respuestas de DPO v2 son ~23% más cortas (150.6 palabras de promedio contra 194.9 del base). Parte de la mejora de grounding puede venir de afirmar menos, y la eligibility baja 5 puntos.
- Es una sola corrida con un solo juez sobre 100 preguntas.
- Los resultados de v1 sobre 300 preguntas (`05_eval_opus.py` / `05b`), el juez local (`05c`) y el AUROC del probe (`01`) solo se imprimieron por consola y no quedaron guardados.

Los números salen de `judge_results_v2.jsonl`, `judge_results_dpo_v2_minimal.jsonl` y `eligibility_results_v2.jsonl`.

## Pipeline

Todos los scripts leen y escriben archivos en el directorio actual. Se corren desde la raíz del repo, en orden.

### v1 — DPO guiado por probe

| Script | Qué hace | Salida |
|---|---|---|
| `01_train_probe.py` | Extrae el promedio de la capa 24 sobre los tokens de la respuesta en RAGTruth (4000 train / 1000 test) y entrena una regresión logística (alucinación sí/no). | `probe.joblib`, `X_*.npy`, `y_*.npy` |
| `02_generate.py` | 1500 prompts de CNN/DailyMail + 1500 de MS MARCO, 5 respuestas por prompt con vLLM (T=0.7). | `rollouts.jsonl` |
| `03_score_pairs.py` | Puntúa cada respuesta con el probe y elige el par con mayor diferencia de riesgo (≥ 0.05) y longitudes parecidas (≤ 15%). | `dpo_pairs.jsonl` (1342 pares) |
| `04_train_dpo.py` | DPO con LoRA (r=16, β=0.1, lr=5e-6, 1 época) y merge. | `qwen3-8b-dpo-merged/` |

### Evaluación (iteraciones)

| Script | Qué hace | Salida |
|---|---|---|
| `05_eval_opus.py` | Genera con base y DPO v1 sobre 300 preguntas de FACTS y juzga con Opus usando un prompt estricto. | `eval_base.json`, `eval_dpo.json` |
| `05b_judge_only.py` | Vuelve a juzgar las predicciones guardadas (con `max_tokens` corregido). | — |
| `05_eval_v2.py` | 100 preguntas, con prompt de sistema estilo FACTS y juez menos estricto. | `eval_base_v2.json`, `eval_dpo_v2.json` |
| `05c_judge_local.py` | La misma evaluación con Qwen3-14B como juez local (con thinking). | — |
| `05d_judge_claude_v2.py` | Juez Claude con guardado incremental (se puede retomar). | `judge_results_v2.jsonl` |

### v2 — DPO con edición mínima

| Script | Qué hace | Salida |
|---|---|---|
| `06_gen_dpo_v2.py` | 800 documentos de GovReport (cortados a 6500 tokens) con 5 tipos de pedido. El base responde (greedy) y Claude Sonnet juzga y, si hace falta, corrige con edición mínima. Se puede retomar. | `dpo_v2_rollouts.json`, `dpo_v2_minimal_pairs.jsonl` (530 pares de 617 docs revisados), `dpo_v2_checked_ids.txt` |
| `07_train_dpo_v2.py` | DPO con LoRA (r=32 en todas las proyecciones, β=0.05, lr=1e-5, 2 épocas, max_length=8192) y merge. | `qwen3_8b_dpo_v2_merged/` |
| `08_eval_dpo_v2.py` | Genera con DPO v2 sobre las 100 preguntas de FACTS, juzga con Opus y compara contra el base. | `eval_dpo_v2_minimal.json`, `judge_results_dpo_v2_minimal.jsonl` |
| `09_eval_eligibility.py` | Juez de eligibility (si la respuesta atiende el pedido) y score final = eligible ∧ grounded. | `eligibility_results_v2.jsonl` |

## Setup

Se corrió en una A100 PCIe de 40 GB (Vast.ai, imagen PyTorch) con Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=...            # para 05*, 06, 08, 09
export OPUS_MODEL_ID=claude-opus-5-5     # juez (default)
export EDITOR_MODEL_ID=claude-sonnet-5-5 # editor de 06 (default)
```

Los scripts con guardado incremental (`05d`, `06`, `08`, `09`) saltean los índices que ya están en sus archivos de resultados. Para correrlos desde cero hay que borrar esos archivos primero.

## Qué está y qué no está en el repo

Incluido: todos los scripts, el probe entrenado (`probe.joblib`), las predicciones de evaluación (`eval_*.json`) y los resultados de los jueces (`*_results_*.jsonl`).

Excluido por tamaño (ver `.gitignore`). Esto queda solo en el servidor, en `/workspace/latent_replica`:

| Archivo | Tamaño |
|---|---|
| `X_train.npy`, `X_test.npy`, `y_*.npy` | ~82 MB |
| `rollouts.jsonl` | 23 MB |
| `dpo_pairs.jsonl` | 7.7 MB |
| `dpo_v2_rollouts.json` | 53 MB |
| `dpo_v2_minimal_pairs.jsonl` | 20 MB |
| `qwen3-8b-dpo-merged/`, `qwen3_8b_dpo_v2_merged/` | 16 GB cada uno |
