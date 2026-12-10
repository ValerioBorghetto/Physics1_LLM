#Mixture of expert implementation
import torch
import torch.nn as nn
import torch.nn.functional as F


#Expert Feed Forward Network
class ExpertFFN(nn.Module):
    def __init__(self, d_model, d_hidden, dropout=0.1):
        super().__init__()
        self.f1 = nn.Linear(d_model, d_hidden)
        self.act = nn.GELU()
        self.dropout=nn.Dropout(dropout)
        self.f2=nn.Linear(d_hidden, d_model)
    def forward(self, x):
        x=self.f1(x)
        x=self.act(x)
        x=self.dropout(x)
        x=self.f2(x)
        return x

#Mixture of Expert Layer
class SparseMoE(nn.Module):
    #Loss = loss balance loss (balance experts usage) + z loss (regularise logits) + task loss
    def __init__(self, d_model, d_hidden, n_experts=4, top_k=2, aux_coef=0.01, z_coef=1e-4, dropout=0.1):
        super().__init__()
        if not 1<= top_k <= n_experts:
            raise ValueError("1<= top_k <= n_experts")
        self.n_experts = n_experts
        self.top_k=top_k
        self.aux_coef=aux_coef
        self.z_coef=z_coef

        self.router=nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([ExpertFFN(d_model, d_hidden, dropout) for _ in range(n_experts)])

    def forward(self, x, return_stats=False):
        shape=x.shape
        flat=x.reshape(-1, shape[-1]) #flat data
        N = flat.shape[0] #number of tokens
        
        #routing
        with torch.autocast(device_type=x.device.type, enabled=False):
            router_logits = self.router(flat.float())  # FP32 router logits, also under AMP
            router_probs=F.softmax(router_logits, dim=-1)
        #top-k: top-n experts
        top_probs, top_idx = router_probs.topk(self.top_k, dim=-1) #[N, top_k] both top_probs, top_idx. take only top-k experts as (probability, expert index)
        if self.top_k >1:
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True) #normalize top-k probabilities, except fro top-1
        else:
            top_probs=top_probs

        #using expert
        result = torch.zeros_like(flat) #[N, d_model] # each token is embedded
        
        #Now iteration over experts, for each expert which token has chosen it 
        #and its contribution. In the end all contributions are summed.
        for e, expert in enumerate(self.experts):
            #find tokens that have chosen this expert
            mask = (top_idx == e).nonzero(as_tuple=False) #[N_e, 2] where N_e is the number of tokens that have chosen this expert. Each row is (token_index, expert_slot) for N_e times.
            if mask.numel() == 0:
                continue
            token_ids=mask[:,0] #all ids of tokens that have chosen this expert
            expert_slot=mask[:,1] #slot nel top_k (0 se è stata la prima scelta del router, 1 se è stata la seconda)
            expert_input = flat.index_select(0, token_ids) #[N_e, d_model] #embedded tokens that have chosen this expert
            expert_output = expert(expert_input) #[N_e, d_model] #expert output for these tokens
            
            weights = top_probs[token_ids, expert_slot].to(result.dtype).unsqueeze(-1)# unsqueeze(-1): [N_e] -> [N_e, 1]
            weighted = expert_output.to(result.dtype) * weights # AMP: aligning dtypes
            result.index_add_(0, token_ids, weighted)

        #Losses
        #balancing loss
        counts = torch.bincount(top_idx.reshape(-1), minlength=self.n_experts)
        fraction = counts.float() / (N * self.top_k)
        mean_prob = router_probs.mean(dim=0) 
        loss_bal = self.n_experts * (fraction.detach() * mean_prob).sum()
        #router loss
        loss_z = torch.logsumexp(router_logits, dim=-1).square().mean()
        #auxiliary loss
        aux_loss = self.aux_coef * loss_bal + self.z_coef * loss_z

        #Stats
        stats = None
        if return_stats:
            stats = {
                'counts': counts.detach(),
                'fraction': fraction.detach(),
                'mean_prob': mean_prob.detach(),
                'top_idx': top_idx.detach().reshape(*shape[:-1], self.top_k),
                'gates': top_probs.detach().reshape(*shape[:-1], self.top_k),
                'loss_bal_unweighted': loss_bal.detach(),
                'loss_z_unweighted': loss_z.detach(),
            }

        # Ripristiniamo [B, T, d_model], identica alla forma in ingresso.
        return result.reshape(shape), aux_loss, stats

#Transformer block (with MoE)
class TransformerBlock(nn.Module):
    """Transformer causale pre-norm con FFN dense oppure MoE."""

    def __init__(self, d_model, n_heads, dropout, is_moe=False,
                 n_experts=4, top_k=2, expert_hidden=None,
                 aux_coef=0.01, z_coef=1e-4):
        super().__init__()
        self.is_moe = is_moe

        # Primo ramo: self-attention identica per Dense e MoE.
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)

        # Secondo ramo: feed-forward network.
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        dense_hidden = 4 * d_model

        if is_moe:
            # Default compute-matched per il solo FFN: k*h_expert ~ 4*d.
            if expert_hidden is None:
                expert_hidden = dense_hidden // top_k
            if expert_hidden < 1:
                raise ValueError('expert_hidden deve essere positivo')

            self.ffn = SparseMoE(
                d_model, expert_hidden, n_experts=n_experts,
                top_k=top_k, aux_coef=aux_coef, z_coef=z_coef,
                dropout=dropout
            )
        else:
            # FFN classico: d -> 4*d -> d.
            self.ffn = ExpertFFN(d_model, dense_hidden, dropout)

    def forward(self, x, mask, return_stats=False):
        # PRE-NORM: normalizzazione prima della self-attention.
        z = self.norm1(x)

        # Query, key e value derivano dallo stesso tensore (self-attention).
        # La maschera impedisce a ogni token di vedere il futuro.
        attended, _ = self.attn(z, z, z, attn_mask=mask, need_weights=False)
        x = x + self.dropout1(attended)  # prima residual connection

        # PRE-NORM prima del ramo FFN.
        z = self.norm2(x)

        if self.is_moe:
            z, aux, stats = self.ffn(z, return_stats=return_stats)
        else:
            z = self.ffn(z)
            aux = x.new_zeros((), dtype=torch.float32)
            stats = None

        x = x + self.dropout2(z)  # seconda residual connection
        return x, aux, stats

#Final GPTMoE
class MoEGPTModel(nn.Module): 
    def __init__(self, cfg, moe_layers=None, n_experts=4, top_k=2,
                 expert_hidden=None, aux_coef=0.01, z_coef=1e-4):
        super().__init__()

        d = cfg['emb_dim']
        n_layers = cfg['n_layers']
        if not 1 <= top_k <= n_experts:
            raise ValueError('Deve valere 1 <= top_k <= n_experts')
        if n_layers < 1:
            raise ValueError('Serve almeno un Transformer block')

        # Default: rendiamo MoE soltanto l'ultimo Transformer block.
        # () equivale a un modello tutto dense.
        if moe_layers is None:
            moe_layers = (n_layers - 1,)
        moe_layers = set(moe_layers)
        if any(i < 0 or i >= n_layers for i in moe_layers):
            raise ValueError('Indice di un layer MoE non valido')

        # Componenti mantenuti dall'architettura GPT originale.
        self.tok_emb = nn.Embedding(cfg['vocab_size'], d)
        self.pos_emb = nn.Embedding(cfg['context_length'], d)
        self.drop = nn.Dropout(cfg['drop_rate'])

        # ModuleList al posto di nn.TransformerEncoder: ciascun blocco
        # restituisce anche la propria auxiliary loss e le statistiche.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d, n_heads=cfg['n_heads'], dropout=cfg['drop_rate'],
                is_moe=(i in moe_layers), n_experts=n_experts,
                top_k=top_k, expert_hidden=expert_hidden,
                aux_coef=aux_coef, z_coef=z_coef
            )
            for i in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d)
        self.out_head = nn.Linear(d, cfg['vocab_size'], bias=False)

    def forward(self, idx, return_aux=False, collect_stats=False):
        # idx: [B, T] di interi, ciascuno e' un token ID.
        B, T = idx.shape
        if not 1 <= T <= self.pos_emb.num_embeddings:
            raise ValueError('Lunghezza della sequenza non valida')

        # Somma embedding del token e della sua posizione.
        tok = self.tok_emb(idx)  # [B, T, d]
        pos = self.pos_emb(torch.arange(T, device=idx.device))  # [T, d]
        x = self.drop(tok + pos)  # broadcasting sulle B sequenze

        # True sopra la diagonale: posizioni future non accessibili.
        mask = torch.triu(
            torch.ones(T, T, dtype=torch.bool, device=idx.device), diagonal=1
        )

        aux_total = x.new_zeros((), dtype=torch.float32)
        stats_all = {}

        # Attraversiamo in ordine i blocchi Dense/MoE configurati.
        for i, block in enumerate(self.blocks):
            x, aux, stats = block(x, mask, return_stats=collect_stats)
            aux_total = aux_total + aux
            if collect_stats and stats is not None:
                stats_all[i] = stats

        # Ogni token ottiene un logit per ciascun token del vocabolario.
        logits = self.out_head(self.norm(x))  # [B, T, vocab_size]

        # Interfaccia compatibile con la generazione del GPT dense.
        if collect_stats:
            return logits, aux_total, stats_all
        if return_aux:
            return logits, aux_total
        return logits