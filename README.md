# Physics1_LLM — Training a Physics Language Model from Scratch

Physics1_LLM explores how small decoder-only Transformers learn from physics text and mathematical expressions. The repository contains two pipelines:

- **`didactic_llm/`** — an end-to-end introduction to pretraining a Dense language model from scratch and fine-tuning it on instruction Q&A.
- **Repository root** — a comparison of Dense and sparse Mixture-of-Experts (MoE) models trained on the same corpus with the same tokenizer and batch order.

## `didactic_llm/` — Dense baseline

`llm.py` defines the original Dense Transformer. `data_loader.py` turns the Physics 1 corpus in `data/` into sequences for next-token prediction, and `training.py` implements the loss, evaluation, and training loop. `pretraining_single.py` runs pretraining, while `finetuning_improved.py` handles instruction fine-tuning.

## Repository root — Dense and MoE comparison

`pretraining_comparison.py` trains two variants of the architecture defined in `moe.py`. The **Dense** variant uses one feed-forward network per Transformer block. The **MoE** variant uses four experts per block and routes each token to two of them. The expert widths are chosen so that the active feed-forward computation per token is comparable across the two variants.

`performances_utils.py` evaluates the checkpoints, and `chatting.py` loads either variant for interactive generation from the terminal.

| Parameter | Didactic Dense baseline | Current Dense and MoE comparison |
|---|---|---|
| Transformer | 4 layers, 4 attention heads, `d_model=192` | 8 layers, 5 attention heads, `d_model=320` |
| Context window | 256 tokens | 256 tokens |
| Tokenizer | GPT-2 BPE, 50,257 tokens | Custom BPE trained on the corpus, 8,192 tokens |
| Token embeddings and output head | Separate weights, accounting for ~19.3M of ~21.1M parameters | Shared weights in both variants |
| Pretraining data | Custom Physics 1 corpus | Physics 1, Physics 2, and mathematics, with ~15M training tokens |
| Training setup | FP32 pretraining with AdamW, followed by FP16 instruction fine-tuning | 5 pretraining epochs with AdamW, learning rate `3e-4`, batch size 4, and BF16 on supported GPUs |

## Preliminary results

On the expanded corpus, the current **Dense** model's validation cross-entropy decreased from **4.378 after epoch 1** to **3.983 after epoch 2**. 

The evaluation pipeline compares the two architectures using held-out cross-entropy, perplexity, and next-token accuracy. It also records training throughput and peak GPU memory.

## Research direction

The current models process natural language and mathematical formulas as text. Future work will explore explicit representations of numerical quantities, equations, and graphs, and investigate whether different kinds of physics content produce distinct expert-routing patterns.