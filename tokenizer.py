#Tokenizer custom: training and class
from pathlib import Path
import hashlib
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

CORPUS = Path("data/physics1_book/physics_corpus_v2/train.txt")
VOCAB_SIZE = 8192
TOKENIZER_PATH = Path(f"tokenizer_bpe_{VOCAB_SIZE}.json")

def train_tokenizer():
    """Train a BPE tokenizer"""
    tokenizer = Tokenizer(models.BPE()) #define a custom BPE tokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False) # using utf-8 bytes
    tokenizer.decoder =decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<|endoftext|>"],)
    tokenizer.train(files=[str(CORPUS)], trainer=trainer)
    tokenizer.save(str(TOKENIZER_PATH))
    print(f"Tokenizer trained and saved to {TOKENIZER_PATH}")

class PhysicsTokenizer:

    def __init__(self, path=TOKENIZER_PATH):
        path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(path))
        self.n_vocab = self.tokenizer.get_vocab_size()
        self.name = f"bpe_{self.n_vocab}"
        fingerprint=hashlib.sha256(path.read_bytes()).hexdigest()[:12] # compute a fingerprint of the tokenizer file
        print(f"Loaded tokenizer from {path} with vocab size {self.n_vocab} and fingerprint {fingerprint}")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(list(map(int, ids)), skip_special_tokens=False)

    #Funzione presa per risparmiare RAM, non scritta: tokenizza grandi testi in chunk per ridurre l'uso di RAM
    def encode_to_numpy(self, text, chunk_size=200_000):
        """Encode large texts in chunks to reduce peak RAM usage."""

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Prefer splitting at newline boundaries.
            if end < len(text):
                newline = text.rfind("\n", start, end)
                if newline >= start:
                    end = newline + 1

            # Tokenize only the current chunk.
            ids = self.encode(text[start:end])
            chunks.append(np.asarray(ids, dtype=np.uint16))

            start = end

        return np.concatenate(chunks)



if __name__ == "__main__":
    train_tokenizer()    