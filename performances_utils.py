"""
import torch
import tiktoken

from llm import GPTModel, generate_text_simple


# Stessa configurazione usata in pretraining e fine-tuning
GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 256,
    "emb_dim": 192,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Carica il modello finetuned
model = GPTModel(GPT_CONFIG)

state_dict = torch.load(
    "model_finetuned_physics1.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.to(device)
model.eval()

# 2. Carica lo stesso tokenizer del training
tokenizer = tiktoken.get_encoding("gpt2")


# 3. Funzione di inference
def generate_response(instruction):
    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{instruction}"
        "\n\n### Response:\n"
    )

    encoded = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoded], device=device)

    if input_ids.shape[1] >= GPT_CONFIG["context_length"]:
        raise ValueError("Prompt troppo lungo per il modello")

    max_new_tokens = min(
        150,
        GPT_CONFIG["context_length"] - input_ids.shape[1]
    )

    with torch.inference_mode():
        output_ids = generate_text_simple(
            model=model,
            idx=input_ids,
            max_new_tokens=max_new_tokens,
            context_size=GPT_CONFIG["context_length"]
        )

    # Decodifica solo i token generati
    generated_ids = output_ids[0, input_ids.shape[1]:].tolist()
    response = tokenizer.decode(generated_ids)

    # Interrompe la risposta se compare un separatore
    response = response.split("### Instruction:")[0]
    response = response.split("### Response:")[0]
    response = response.split("<|endoftext|>")[0]

    return response.strip()


if __name__ == "__main__":
    while True:
        instruction = input("\nYou: ")

        if instruction.lower() in ("exit", "quit"):
            break

        response = generate_response(instruction)
        print(f"\nModel: {response}")
"""
import csv
import math
import torch
from torch.nn import functional as F

def parameter_stats(model):
    total_params = sum(p.numel() for p in model.parameters())
    blocks = sum(p.numel() for p in model.blocks.parameters())
    inactive = 0
    for block in model.blocks:
        if block.is_moe:
            ffn = block.ffn
            expert_params = sum(p.numel() for p in ffn.experts[0].parameters())
            inactive += expert_params * (ffn.n_experts - ffn.top_k)
    return dict(params=total_params, transformer_params=blocks, transformer_pct=100 * blocks / total_params, active_params=total_params - inactive)


@torch.inference_mode()
def evaluate(model, loader, device, amp=False, routing=False):
    """Cross entropy, perplexity, accuracy next-token prediction"""
    model.eval()
    nll, top1, top5, n = 0.0,0,0,0
    counts={}
    for x,y in loader:
        x,y=x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            if routing:
                logits, _, stats = model(x,collect_stats=True)
                for layer, s in stats.items():
                    counts[layer]=counts.get(layer,0)+s["counts"]
            else:
                logits=model(x)
            nll += F.cross_entropy(logits.flatten(0,1), y.flatten(), reduction="sum").item()
        # Top-5 logits are the ones with the highest probabilities
        matches = logits.topk(min(5, logits.size(-1)), dim=-1).indices == y.unsqueeze(-1)
        top1 += matches[...,0].sum().item() #select the coloumn along the last dimension (the top-1 prediction)
        top5 += matches.any(dim=-1).sum().item() #any returns True if any of the top-5 predictions match the target
        n += y.numel()
        del logits
    ce = nll/n
    result = dict(ce=ce, perplexity=math.exp(ce) if ce < 700 else math.inf, top1_acc=top1/n, top5_acc=top5/n, router_entropy = None, router_load=None)
    if counts:
        #Normalizing entropy by the number of tokens seen. 1 = uniform distribution, 0 = all tokens routed to one expert
        fractions = {layer: c.float()/c.sum() for layer, c in counts.items()}
        entropy = [-(p*p.clamp_min(1e-12).log()).sum().item()/math.log(len(p)) if len(p) > 1 else 1.0 for p in fractions.values()]
        result.update(router_entropy=sum(entropy)/len(entropy), router_load=str({i: p.cpu().tolist() for i, p in fractions.items()}))
    return result

#Small benchmark: prompt, generate, measure (0-based). Pre-trained model is validate only on generation, without any instruction
QUESTIONS = [
    ("A body starting from rest accelerates at 3 m/s^2 for 4 s. Its final speed is", [" 7 m/s", " 12 m/s", " 24 m/s", " 6 m/s"], 1),
    ("A force of 8 N acts on a mass of 2 kg. The acceleration is", [" 4 m/s^2", " 16 m/s^2", " 6 m/s^2", " 2 m/s^2"], 0),
    ("The momentum of a 3 kg body moving at 4 m/s is", [" 7 kg m/s", " 3 kg m/s", " 12 kg m/s", " 16 kg m/s"], 2),
    ("The kinetic energy of a mass of 2 kg moving at 3 m/s is", [" 6 J", " 18 J", " 3 J", " 9 J"], 3),
    ("For a constant force parallel to displacement, the work is", [" F/s", " F*s", " F+s", " s/F"], 1),
    ("The SI unit of power is the", [" joule", " newton", " watt", " pascal"], 2),
    ("In an isolated system, total linear momentum is", [" conserved", " increasing", " decreasing", " undefined"], 0),
    ("When the net force is zero, a body's velocity is", [" increasing", " decreasing", " oscillating", " constant"], 3),
]
@torch.inference_mode()
def physics_accuracy(model, tokenizer, device, amp=False):
    """Choose the correct answer from a multiple-choice physics question. Returns accuracy and number of questions."""
    model.eval()
    correct = 0
    for prompt, options, answer in QUESTIONS:
        prefix = tokenizer.encode(prompt)
        scores = []
        for option in options:
            ids = tokenizer.encode(prompt + option)
            # Prompt has to remain the same.
            if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
                raise ValueError("Tokenizzazione incompatibile al confine prompt/risposta")
            x = torch.tensor([ids[:-1]], device=device)
            y = torch.tensor(ids[len(prefix):], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)[0, len(prefix)-1:]
                score = -F.cross_entropy(logits, y).item()
            scores.append(score)
        correct += max(range(len(scores)), key=scores.__getitem__) == answer
    return dict(physics_accuracy=correct/len(QUESTIONS), physics_questions=len(QUESTIONS))

def save_results(results, curves):
    """Save results in CSV files."""
    for filename, rows in [("comparison_results.csv", results), ("comparison_curves.csv", curves)]:
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


