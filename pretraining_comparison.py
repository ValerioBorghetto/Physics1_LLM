"""Pre-training Dense vs MoE. Used to compare the architectures and evaluate performances."""
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from moe import MoEGPTModel
from performances_utils import parameter_stats, evaluate, physics_accuracy, save_results
import numpy as np

#Same configuration for all models: corpus, tokenizer, batch, LR
corpus = Path("data/physics1_book/physics_corpus_v2")
tok_custom = True  # se False usa tokenizer gpt2 di tiktoken

CFG = dict(
    vocab_size=8192,#50257,
    context_length=256,
    emb_dim=320,#192,
    n_heads=5, #4,
    drop_rate=0.1,
    qkv_bias=False
)
EPOCHS, BATCH_SIZE, LR = 5, 4, 3e-4
SEEDS = (123,)
EXPERTS, TOP_K = 4, 2
BACKBONES = [  # (embedding dimension, profondita', weight tying)
    #(192, 4, False),  # riferimento senza weight tying
    #(192, 4, True),   # isola l'effetto del weight tying
    #(192, 8, True),   # isola l'effetto della profondita'
    #(192, 16, True),
    (320, 8, True),
    #(384, 12, True),  # opzionale: backbone ancora piu' capiente
]

def make_model(width, depth, tied, is_moe, seed):
    """Dense e MoE condividono attention, norm e residual connections."""
    torch.manual_seed(seed)
    cfg = dict(CFG, emb_dim=width, n_layers=depth)
    # Dense: tuple vuota, NON None. MoE: tutti i blocchi.
    layers = tuple(range(depth)) if is_moe else ()
    # Stesso costo teorico delle FFN attive: k*h_expert = 4*d.
    model = MoEGPTModel(cfg, moe_layers=layers, n_experts=EXPERTS,
                        top_k=TOP_K, expert_hidden=4 * width // TOP_K)
    # Inizializzazione omogenea, importante prima di legare embedding e head.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
    if tied:
        model.out_head.weight = model.tok_emb.weight  # stesso parametro, non copia
    return model

def train(model, train_set, val_loader, device, amp, seed):
    """Next-token prediction da zero; restituisce storia e costo del training."""
    # RNG separato: a parita' di seed ogni modello vede gli stessi batch.
    loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    moe_layers = max(1, sum(b.is_moe for b in model.blocks))
    history, seconds, tokens_seen, peak = [], 0.0, 0, 0
    for epoch in range(EPOCHS):
        model.train()
        ce_sum, n_tokens = 0.0, 0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, aux = model(x, return_aux=True)
                ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                # moe.py somma le aux loss, gia' pesate. Facciamo la media
                # sui layer MoE per non aumentare la penalita' con la profondita'.
                loss = ce + aux / moe_layers
            loss.backward()  # BF16 o FP32: non serve GradScaler
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            ce_sum += ce.detach().item() * y.numel()
            n_tokens += y.numel()
            del logits, ce, aux, loss
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        seconds += time.perf_counter() - start  # esclusa la validation
        tokens_seen += n_tokens
        val = evaluate(model, val_loader, device, amp)
        history.append(dict(epoch=epoch+1, tokens=tokens_seen,
                            train_ce=ce_sum/n_tokens, val_ce=val["ce"]))
        print(f"Epoch {epoch+1}: train CE={ce_sum/n_tokens:.3f}, val CE={val['ce']:.3f}")
    cost = dict(tokens=tokens_seen, train_seconds=seconds,
                tokens_per_second=tokens_seen/seconds,
                peak_gpu_mib=peak/2**20 if device.type == "cuda" else None)
    return history, cost

def main():
    import tiktoken
    from data_loader import LargeLLMDataset  # riuso del dataset originale della repo, non LLMDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if tok_custom:
        from tokenizer import PhysicsTokenizer
        tokenizer = PhysicsTokenizer()
    else:
        tokenizer = tiktoken.get_encoding("gpt2")

    # Split PRIMA delle finestre: nessuna finestra attraversa train/val/test.
    datasets = [
        LargeLLMDataset(
            corpus / f"{split}.txt",
            tokenizer,
            CFG["context_length"],
            CFG["context_length"]
        )
        for split in ("train", "validation", "test")
    ]
    train_set, val_set, test_set = datasets

    val_loader, test_loader = [DataLoader(ds, batch_size=BATCH_SIZE)
                               for ds in (val_set, test_set)]
    print(f"Device: {device}; BF16: {amp}; finestre: {[len(ds) for ds in datasets]}")
    results, curves = [], []
    for seed in SEEDS:
        for width, depth, tied in BACKBONES:
            for is_moe in (False, True):
                name = f"{'MoE' if is_moe else 'Dense'}_d{width}_L{depth}_tied{int(tied)}"
                print(f"\n{name}, seed={seed}")
                model = make_model(width, depth, tied, is_moe, seed).to(device)
                params = parameter_stats(model)
                history, cost = train(model, train_set, val_loader, device, amp, seed)

                # Salvataggio del modello pretrained.
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": dict(CFG, emb_dim=width, n_layers=depth),
                    "is_moe": is_moe,
                    "tied": tied,
                    "moe_layers": tuple(range(depth)) if is_moe else (),
                    "n_experts": EXPERTS,
                    "top_k": TOP_K,
                    "expert_hidden": 4 * width // TOP_K,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "tokenizer": "tokenizer_bpe_8192.json",
                    "corpus": str(corpus)
                }, f"{name}_corpusv2_seed{seed}.pth")

                # Test del modello finale: tutti hanno visto lo stesso budget di token.
                test = evaluate(model, test_loader, device, amp, routing=is_moe)
                physics = physics_accuracy(model, tokenizer, device, amp)
                row = dict(model=name, seed=seed, **params, **cost,
                           **{f"test_{k}": v for k, v in test.items()}, **physics)
                results.append(row)
                curves.extend(dict(model=name, seed=seed, **h) for h in history)
                print(row)
                save_results(results, curves)  # salva dopo ogni modello

                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
