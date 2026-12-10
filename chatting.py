"""Chatting module from terminal"""
import argparse
import torch
from tokenizers import Tokenizer
from moe import MoEGPTModel
import re

max_token = 100 #maximum token for the answer
temperature=0.8 #temperature for the softmax

@torch.inference_mode()
def answer(model, tokenizer, prompt, device):
    """Answer a prompt"""
    ids = tokenizer.encode(prompt).ids
    new = []
    context_length = model.pos_emb.weight.shape[0] 
    eos = tokenizer.token_to_id("<|endoftext|>")
    for _ in range(max_token):
        x = torch.tensor([ids[-context_length:]], device=device)
        logits = model(x)[:,-1,:] # [:,-1,:] because we only need the last token's logits
        probs=torch.softmax(logits/temperature, dim=-1) 
        token=torch.multinomial(probs, 1).item() #sample a token from the distribution
        if token==eos:
            break
        ids.append(token)
        new.append(token)
        answer = tokenizer.decode(new)
        if "\nQ:" in answer:
            return answer.split("\nQ:", 1)[0].strip() #stop if the model starts asking a new question
    return tokenizer.decode(new).strip()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default = "MoE_d320_L8_tied1_corpusv2_seed123.pth" ,help = "Path to the model checkpoint")
    parser.add_argument("--tokenizer", default="tokenizer_bpe_8192.json", help = "Path to the tokenizer")
    parser.add_argument("--heads", type=int, default=5, help = "Number of attention heads")
    parser.add_argument("--topk", type=int, default=2, help = "Top-k for MoE routing")
    args=parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt.get("model", ckpt)))
    vocab, width = weights["tok_emb.weight"].shape
    if vocab != tokenizer.get_vocab_size():
        raise ValueError(f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model vocab size {vocab}")

    # Determining the number of layers and whether the model is MoE or Dense
    layer_ids = {
        int(match.group(1))
        for key in weights
        if (match := re.search(r"(?:^|\.)blocks\.(\d+)\.", key))
    }
    if not layer_ids:
        parser.error("Non trovo i layer 'blocks.N' nel checkpoint.")
    n_layers = max(layer_ids) + 1

    # I layer MoE hanno router ed esperti. Nel Dense queste chiavi non esistono.
    moe_layers = tuple(
        sorted({
            int(match.group(1))
            for key in weights
            if (match := re.search(r"(?:^|\.)blocks\.(\d+)\.ffn\.router\.weight$", key))
        })
    )
    is_moe = bool(moe_layers)

    cfg = dict(vocab_size=vocab, emb_dim=width, n_layers=n_layers, n_heads=args.heads, context_length=weights["pos_emb.weight"].shape[0], drop_rate=0.0, qkv_bias=False)
    if is_moe:
        n_experts = weights[f"blocks.{moe_layers[0]}.ffn.router.weight"].shape[0]
        expert_hidden = 4 * width // args.topk
        model = MoEGPTModel(cfg, moe_layers=moe_layers, n_experts=n_experts, top_k=args.topk, expert_hidden=expert_hidden)
        print(f"Loaded MoE model with {n_layers} layers, {len(moe_layers)} MoE layers, {n_experts} experts, top_k={args.topk}, width={width}, heads={args.heads}")
    else:
        model=MoEGPTModel(cfg, moe_layers=())
        print(f"Loaded Dense model with {n_layers} layers, width={width}, heads={args.heads}")

    model.load_state_dict(weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    print("Model loaded. Ready to chat!")
    story = ""
    while True:
        try:
            question = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == "/esc":
            break
        if question:
            prompt = story + f"Q: {question}\nA:"
            response = answer(model, tokenizer, prompt, device)
            print("Physics1_LLM >", response)
            story = prompt + " " + response + "\n"


if __name__ == "__main__":
    main()   