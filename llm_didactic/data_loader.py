from importlib.metadata import version


print("Torch version", version("torch"))
print("Tiktoken version", version("tiktoken"))

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset

max_length=10 #lunghezza dei chunk
stride=10#di quanto scorre ogni batch
batch_size=8 #dimensione di ogni batch
vocab_size_gpt2=50257 #dinemnsione del vocabolario di input
vocab_size_custom=52000
context_lenght=1024#per il positional encoding
inner_dim=257#dimensione dell'embedding

#Mi serve una classe che divida il testo in chunk e consideri lo slide, per avere chunk di input e di output

class LLMDataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_txt_tok = []
        self.target_txt_tok = []

        token_txt = tokenizer.encode(txt) #tokenizza il testo
        if hasattr(token_txt, "ids"):
            token_txt = token_txt.ids

        #loop per definirie i chunkl con lo stride
        for i in range(0, len(token_txt)-max_length, stride):
            input_chunk = token_txt[i:i+max_length]
            output_chunk = token_txt[i+1:max_length+1+i]
            self.input_txt_tok.append(torch.tensor(input_chunk))
            self.target_txt_tok.append(torch.tensor(output_chunk))
    #metodi necessari per far capire a pytorch che è una classe indicizzabile
    def __len__(self):
        return len(self.input_txt_tok)

    def __getitem__(self, idx):
        return self.input_txt_tok[idx], self.target_txt_tok[idx]

#Ora, grazie alla classe che tokenizza e divide il testo, posso creare il DataLoader
def create_dataloader_v1(txt, batch_size, max_length, stride):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = LLMDataset(txt, tokenizer, max_length, stride)
    dataloader=DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    return dataloader
"""
def create_dataloader_custom(txt, batch_size, max_length, stride):
    from tokenizers import ByteLevelBPETokenizer #funzione di huggingface
    tokenizer=ByteLevelBPETokenizer()
    tokenizer.train(files="data/physics_pretraining.txt", vocab_size=vocab_size_custom, min_frequency=2, special_tokens=[
    "<s>",
    "<pad>",
    "</s>",
    "<unk>",
    "<mask>",
])
    tokenizer.save_model("PhysicsBPE")
    dataset=LLMDataset(txt, tokenizer, max_length, stride)
    dataloader=DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    return dataloader
"""    

#New dataset loader to manage bigger amount of data: token cache stored as uint16 .npy.
from pathlib import Path
import numpy as np
class LargeLLMDataset(Dataset):
    def __init__(self, path, tokenizer, max_length=256, stride=256):
        path = Path(path)
        self.max_length, self.stride = max_length, stride
        if max_length <= 0 or stride <= 0:
            raise ValueError('max_length and stride must be positive')
        if tokenizer.n_vocab > 65536:
            raise ValueError('uint16 cache supports vocabularies up to 65536 tokens')
        cache = path.with_suffix(path.suffix + f'.{tokenizer.name}.uint16.npy')
        if not cache.exists() or cache.stat().st_mtime < path.stat().st_mtime:
            print(f'Tokenizing {path} (one-time cache creation)', flush=True)
            # Direct NumPy output avoids a Python list of 100M integers.
            text = path.read_text(encoding='utf-8')
            tokens = tokenizer.encode_to_numpy(text)
            del text
            tmp = cache.with_suffix('.tmp.npy')
            np.save(tmp, tokens.astype(np.uint16, copy=False))
            del tokens
            tmp.replace(cache)
        self.tokens = np.load(cache, mmap_mode='r')
        self.n = max(0, (len(self.tokens)-max_length+stride-1)//stride)
        print(f'{path.name}: {len(self.tokens):,} GPT-2 tokens; {self.n:,} windows', flush=True)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if i < 0 or i >= self.n:
            raise IndexError(i)
        j = i*self.stride
        chunk = self.tokens[j:j+self.max_length+1].astype(np.int64)
        return torch.from_numpy(chunk[:-1].copy()), torch.from_numpy(chunk[1:].copy())

