# -*- coding: utf-8 -*-
# %% [markdown]
# COMP4153 NLP Lab 9 — Python script converted from the supplied notebook.
# Markdown explanations are retained as comments.
# In VS Code, use "Run Cell" on # %% cells, or run the entire script.

# %% [markdown]
# # COMP4153 Natural Language Processing
# # Lab 9 — Prompt Tuning, LoRA and QLoRA
#
# **Duration:** approximately 2 hours  
# **Environment:** Jupyter Notebook / Google Colab  
# **Device:** CPU or CUDA GPU; the main activities run offline  
# **Prerequisites:** Python, PyTorch, NumPy, pandas and Matplotlib
#
# This lab explores **prompt tuning**, **LoRA** and **QLoRA** through hands-on experiments with a compact autoregressive language model.
#
# **Learning outcomes**
#
# - Construct soft prompts and their combined input embeddings $H=[P;E(x)]$.
# - Calculate the **response-only, teacher-forced SFT loss** under a frozen autoregressive language model.
# - Implement a low-rank layer update $h=W_0u+\frac{\alpha}{r}BAu$ and verify matrix dimensions and trainable parameters.
# - Explain and simulate **QLoRA**: store frozen base-model weights in 4-bit NF4 codes, temporarily reconstruct weights for computation, and train LoRA adapters.
# - Distinguish trainable parameters, base-weight storage, and temporary computation memory.
#
# > **Implementation note.** We train a small causal Transformer on synthetic examples to obtain a reproducible frozen base model. The QLoRA demonstration uses an NF4 codebook, block scaling and packed 4-bit codes to illustrate the computations; it is not an optimised bitsandbytes GPU implementation.

# %% [markdown]
# ## 0.1 Imports, reproducibility and device

# %%
# Standard library functions for copies, mathematical operations and reproducibility.
import copy
import math
import os
import random
import time

# Arrays and readable result tables.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# PyTorch handles the tiny causal Transformer and automatic differentiation.
import torch
from torch import nn
import torch.nn.functional as F

SEED = 42

def set_seed(seed=SEED):
    """Use the same seed when comparing PEFT variants."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    # Tiny models often run faster with a modest number of CPU threads.
    torch.set_num_threads(min(4, os.cpu_count() or 1))

print("PyTorch:", torch.__version__, "| Device:", device)

# %% [markdown]
# ## 0.2 Synthetic data and response tokens
#
# We use **sentiment classification** as a running example. The model receives an input context $x$ and predicts a response $y$ such as `it is positive`.
#
# - **Base-model training:** learn the usual meaning of positive and negative words.
# - **Adaptation task:** learn a deliberately *reversed* labelling rule on the same inputs. This controlled change makes it easy to see which parameters must change. It is a **synthetic teaching experiment**, not a recommended real sentiment-classification task.
# - **Held-out examples:** use input–response pairs not seen by the adaptation optimiser.
#
# All examples use the same token lengths to keep the response-only loss transparent. The model vocabulary contains whole words; a production LLM would use a subword tokenizer.

# %%
POSITIVE_WORDS = ["great", "excellent", "amazing", "pleasant", "wonderful", "reliable"]
NEGATIVE_WORDS = ["poor", "awful", "terrible", "bad", "unreliable", "disappointing"]
FEATURES = ["battery", "screen", "camera", "speaker", "keyboard", "network"]

# Each context has the fixed pattern: review <feature> feels <adjective>.
# Each target response has three words: it is positive / it is negative.
examples = [
    (f"review {feature} feels {word}", f"it is {label}")
    for feature in FEATURES
    for label, words in [("positive", POSITIVE_WORDS),
                         ("negative", NEGATIVE_WORDS)]
    for word in words
]
random.Random(SEED).shuffle(examples)

# Special tokens delimit the input context and the response.
SPECIAL_TOKENS = ["<pad>", "<bos>", "<sep>", "<eos>"]
words = sorted({word for x, y in examples for word in (x + " " + y).split()})
vocab = SPECIAL_TOKENS + words
word_to_id = {word: i for i, word in enumerate(vocab)}
id_to_word = {i: word for word, i in word_to_id.items()}

# We include <eos> in the response loss, just like any other target token.
def encode_example(x, y):
    context = [word_to_id["<bos>"]] + [word_to_id[w] for w in x.split()] + [word_to_id["<sep>"]]
    response = [word_to_id[w] for w in y.split()] + [word_to_id["<eos>"]]
    return context, response

# The held-out set is never used to update the adapters.
base_train_rows = examples[:56]
held_out_rows = examples[56:]

def make_tensors(rows):
    contexts, responses = zip(*(encode_example(x, y) for x, y in rows))
    return (torch.tensor(contexts, dtype=torch.long, device=device),
            torch.tensor(responses, dtype=torch.long, device=device))

base_x, base_y = make_tensors(base_train_rows)
test_x, test_y = make_tensors(held_out_rows)

# For the adaptation task, reverse only the target sentiment token.
# The first two tokens ('it is') and <eos> remain unchanged.
def reversed_responses(response_ids):
    reversed_ids = response_ids.clone()
    positive_id = word_to_id["positive"]
    negative_id = word_to_id["negative"]
    reversed_ids[:, 2] = torch.where(response_ids[:, 2] == positive_id,
                                      negative_id, positive_id)
    return reversed_ids

adapt_x, adapt_y = base_x, reversed_responses(base_y)
test_adapt_y = reversed_responses(test_y)

print("Vocabulary size:", len(vocab))
print("Context x shape:", tuple(base_x.shape), "| Target y shape:", tuple(base_y.shape))
print("Illustrative example:", base_train_rows[0])
print("Reversed adaptation target:", [id_to_word[i] for i in adapt_y[0].tolist()])

# %% [markdown]
# ## A1. A tiny decoder-only autoregressive language model
#
# Our tiny autoregressive model has **two causal self-attention blocks**: each position can attend only to itself and earlier positions.
#
# The model uses an embedding lookup $E$ and a token-prediction head. We first train it on the ordinary sentiment task. We then copy and **freeze** those learned parameters as $\theta_0$ for all PEFT experiments.
#
# Unlike the LoRA matrices in later sections, the base-model parameters are fully trained **only during this setup stage**.

# %%
class CausalBlock(nn.Module):
    """One small causal self-attention block; a simplified Transformer layer."""
    def __init__(self, d):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)  # W0 to adapt with LoRA
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, h):
        # The same hidden states produce queries q, keys k and values v.
        z = self.ln1(h)
        q, k, v = self.q_proj(z), self.k_proj(z), self.v_proj(z)

        # Upper-triangular mask: future tokens are invisible to each position.
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        future_positions = torch.triu(
            torch.ones(scores.shape[-2:], dtype=torch.bool, device=h.device),
            diagonal=1,
        )
        scores = scores.masked_fill(future_positions, float("-inf"))
        attention = torch.softmax(scores, dim=-1)

        # Residual connections and a small feed-forward network.
        h = h + self.o_proj(attention @ v)
        return h + self.ff(self.ln2(h))


class TinyCausalLM(nn.Module):
    """A tiny decoder-only model accepting an optional soft-prompt prefix."""
    def __init__(self, vocab_size, d=32, max_positions=32):
        super().__init__()
        self.d = d
        self.prompt_length = 0
        self.embedding = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(max_positions, d)
        self.blocks = nn.Sequential(CausalBlock(d), CausalBlock(d))
        self.final_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids, P=None):
        # E(x): ordinary token embeddings; P is optionally prepended as rows.
        H = self.embedding(input_ids)
        if P is not None:
            # P has shape [m, d]; repeat it across examples in the batch.
            prompt_batch = P.unsqueeze(0).expand(H.shape[0], -1, -1)
            H = torch.cat([prompt_batch, H], dim=1)  # [P; E(x)]

        # Positional information is part of the frozen model, not of P.
        positions = torch.arange(H.shape[1], device=H.device)
        H = H + self.position(positions)[None, :, :]
        return self.lm_head(self.final_norm(self.blocks(H)))


def trainable_parameters(model):
    """Report only parameters for which gradient updates are enabled."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def freeze_model(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model

# %% [markdown]
# ## A2. Teacher forcing and the response-only SFT loss
#
# For prompt tuning, define $H=[P;E(x)]$. The response probability and loss are
#
# $$
# \pi_{\theta_0}(y\mid H)=\prod_{j=1}^{n} p_{\theta_0}(y_j\mid H,y_{<j}),
# \qquad
# \mathcal L_{\mathrm{PT}}(P;x,y)=-\sum_{j=1}^{n}\log p_{\theta_0}(y_j\mid H,y_{<j}).
# $$
#
# The same **response-only** sum is used for ordinary SFT, LoRA and QLoRA; only the *trainable parameter set* changes. Here we append the ground-truth response prefix (`teacher forcing`), then score **only** response tokens, not input-context tokens.
#
# **Implementation detail:** PyTorch's standard cross-entropy usually averages over tokens. Here we explicitly **sum over response tokens per example**, then average over the examples in the batch.

# %%
def response_only_loss(model, x, y):
    """Mean over examples of summed response-token negative log-likelihoods."""
    # Teacher forcing: the model sees x and all response tokens except the last.
    # The target y contains 'it is positive/negative <eos>'.
    inputs = torch.cat([x, y[:, :-1]], dim=1)

    # Soft-prompt models prepend m virtual-token embeddings internally.
    logits = model(inputs)
    m = model.prompt_length
    T = x.shape[1]
    n = y.shape[1]

    # Position T-1 (plus m prompt rows) predicts the FIRST response token.
    # The next positions predict y_2, y_3, ... using teacher forcing.
    response_logits = logits[:, m + T - 1 : m + T - 1 + n, :]
    assert response_logits.shape[:2] == y.shape

    # One negative log-probability for each response token; no x-token loss.
    token_nll = F.cross_entropy(
        response_logits.transpose(1, 2), y, reduction="none"
    )
    # Sum over j=1,...,n, then take the batch mean.
    return token_nll.sum(dim=1).mean()


def fit_adaptation(model, x, y, steps=100, lr=0.04, report_every=0):
    """Optimise exactly the parameters marked trainable; leave others frozen."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable parameters were found")

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    history = []
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = response_only_loss(model, x, y)
        loss.backward()        # Gradients can flow THROUGH frozen layers.
        optimizer.step()       # Only trainable parameters are updated.
        history.append(float(loss.detach().cpu()))
        if report_every and (step + 1) % report_every == 0:
            print(f"step {step+1:3d} | response NLL: {history[-1]:.3f}")
    return history

# %% [markdown]
# ## A3. Obtain and freeze the tiny base model

# %%
set_seed()
base_model = TinyCausalLM(vocab_size=len(vocab), d=32).to(device)

# This is a small TOY training stage, not a downloaded pretrained LLM.
# After this stage we freeze its learned parameters and call them theta_0.
start = time.perf_counter()
base_history = fit_adaptation(base_model, base_x, base_y, steps=180, lr=0.008)
base_seconds = time.perf_counter() - start

print(f"Base training: {base_history[0]:.3f} -> {base_history[-1]:.3f} NLL")
print(f"Held-out ordinary sentiment NLL: {response_only_loss(base_model, test_x, test_y).item():.3f}")
print(f"Base training elapsed: {base_seconds:.2f} s")
print("Base parameters:", sum(p.numel() for p in base_model.parameters()))

# Snapshot the learned base so that all subsequent methods start identically.
base_model = freeze_model(base_model)
assert trainable_parameters(base_model) == 0

# Reversed labels give a new adaptation objective for the same input contexts.
print(f"Reversed-target NLL before adaptation: {response_only_loss(base_model, adapt_x, adapt_y).item():.3f}")

# %% [markdown]
# ## A4. Prompt tuning: learn $P$ while keeping $\theta_0$ frozen
#
# For prompt tuning:
#
# $$
# P\in\mathbb R^{m\times d},\qquad H=[P;E(x)]\in\mathbb R^{(m+T)\times d}.
# $$
#
# Here $P$ consists of **new embeddings**, not ordinary word tokens. The *embedding lookup, Transformer blocks and output head* remain frozen. The soft prompt is prepended **inside the model**, before the input tokens and the teacher-forced response prefix.

# %%
class PromptTunedLM(nn.Module):
    def __init__(self, frozen_base, m=4):
        super().__init__()
        self.base = freeze_model(copy.deepcopy(frozen_base))
        self.prompt_length = m
        d = self.base.d

        # P is the ONLY trainable tensor: one row per virtual prompt token.
        self.P = nn.Parameter(torch.randn(m, d) * 0.02)

    def forward(self, input_ids):
        # The frozen model receives H = [P; E(x)] internally.
        return self.base(input_ids, P=self.P)

set_seed()
prompt_model = PromptTunedLM(base_model, m=4).to(device)

# These checks ensure this is prompt tuning, NOT full fine-tuning.
assert trainable_parameters(prompt_model.base) == 0
assert trainable_parameters(prompt_model) == prompt_model.P.numel()

# Check H's dimensions for a concrete batch, using the defined symbols.
m, d, T = prompt_model.P.shape[0], prompt_model.P.shape[1], adapt_x.shape[1]
H = torch.cat([prompt_model.P.detach(),
               prompt_model.base.embedding(adapt_x[:1]).squeeze(0)], dim=0)
print(f"P: {(m, d)}, E(x): {(T, d)}, H: {tuple(H.shape)}")
print("Trainable parameters (m x d):", trainable_parameters(prompt_model))

prompt_before = response_only_loss(prompt_model, adapt_x, adapt_y).item()
P_before = prompt_model.P.detach().clone()
base_weights_before = [p.detach().clone() for p in prompt_model.base.parameters()]

prompt_history = fit_adaptation(prompt_model, adapt_x, adapt_y,
                                 steps=150, lr=0.08)
prompt_after = response_only_loss(prompt_model, adapt_x, adapt_y).item()
prompt_test_loss = response_only_loss(prompt_model, test_x, test_adapt_y).item()

# P changes, but every pretrained base-model parameter stays identical.
assert not torch.equal(P_before, prompt_model.P.detach())
assert all(torch.equal(w, p.detach())
           for w, p in zip(base_weights_before, prompt_model.base.parameters()))
print(f"Prompt tuning train NLL: {prompt_before:.3f} -> {prompt_after:.3f}")
print(f"Prompt tuning held-out NLL: {prompt_test_loss:.3f}")
print("Base weights unchanged: True")

# %% [markdown]
# ## A5. LoRA: learn a low-rank update to a frozen weight matrix
#
# For a layer input $u$:
#
# $$
# W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}},\quad
# A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
# B\in\mathbb R^{d_{\mathrm{out}}\times r},
# $$
#
# $$
# h=W_0u+\frac{\alpha}{r}BAu,\qquad
# N_{\mathrm{LoRA}}=r d_{\mathrm{in}}+d_{\mathrm{out}} r.
# $$
#
# We adapt only the **value-projection matrix** in the first causal-attention block. This is one possible choice of LoRA target layer, not a claim that production LoRA adapts only one matrix. The same calculation applies to any selected projection.

# %%
class LoRALinear(nn.Module):
    """h = W0*u + (alpha/r)*B*A*u, with frozen W0."""
    def __init__(self, original_linear, r=4, alpha=4):
        super().__init__()
        d_out, d_in = original_linear.weight.shape
        self.r = r
        self.alpha = alpha

        # Freeze W0: we copy its weights into a non-trainable buffer.
        self.register_buffer("W0", original_linear.weight.detach().clone())
        assert original_linear.bias is None  # Attention value projection has no bias.

        # A projects d_in -> r, and B expands r -> d_out.
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.02)
        self.B = nn.Parameter(torch.zeros(d_out, r))

        # Common LoRA initialisation B=0 means the initial update is exactly zero.
        self.scaling = alpha / r

    def forward(self, u):
        base_output = F.linear(u, self.W0)  # W0 u
        adapter_output = F.linear(F.linear(u, self.A), self.B)  # B A u
        return base_output + self.scaling * adapter_output


def make_lora_model(frozen_base, r=4, alpha=None):
    model = freeze_model(copy.deepcopy(frozen_base))
    if alpha is None:
        alpha = r  # alpha/r = 1 in this small controlled example.
    model.blocks[0].v_proj = LoRALinear(model.blocks[0].v_proj, r, alpha)
    return model.to(device)

set_seed()
lora_model = make_lora_model(base_model, r=4, alpha=4)
lora_layer = lora_model.blocks[0].v_proj
print("W0 shape:", tuple(lora_layer.W0.shape))
print("A shape:", tuple(lora_layer.A.shape), "| B shape:", tuple(lora_layer.B.shape))
print("Trainable LoRA parameters:", trainable_parameters(lora_model))
assert trainable_parameters(lora_model) == lora_layer.A.numel() + lora_layer.B.numel()

# Verify the two LoRA branches sum to the adapted layer output.
u = torch.randn(2, 3, lora_layer.W0.shape[1], device=device)
expected = F.linear(u, lora_layer.W0) + (lora_layer.alpha / lora_layer.r) * F.linear(F.linear(u, lora_layer.A), lora_layer.B)
assert torch.allclose(lora_layer(u), expected, atol=1e-6)

W0_before = lora_layer.W0.detach().clone()
lora_before = response_only_loss(lora_model, adapt_x, adapt_y).item()
lora_history = fit_adaptation(lora_model, adapt_x, adapt_y, steps=150, lr=0.08)
lora_after = response_only_loss(lora_model, adapt_x, adapt_y).item()
lora_test_loss = response_only_loss(lora_model, test_x, test_adapt_y).item()
assert torch.equal(W0_before, lora_layer.W0)
print(f"LoRA train NLL: {lora_before:.3f} -> {lora_after:.3f}")
print(f"LoRA held-out NLL: {lora_test_loss:.3f}")
print("Pretrained W0 unchanged: True")

# %% [markdown]
# ## A6. QLoRA: quantise the frozen base and train LoRA adapters
#
# LoRA reduces *trainable* parameters but still needs its frozen base weights. QLoRA additionally stores large frozen matrices in **4-bit NF4** form.
#
# $$
# W_q=\operatorname{quantise}_{\mathrm{NF4}}(W_0),\qquad
# \widetilde W_0=\operatorname{dequantise}(W_q),
# $$
# $$
# h=\widetilde W_0u+\frac{\alpha}{r}BAu.
# $$
#
# - **Before adaptation:** quantise frozen weights into packed 4-bit codes and block scaling values.
# - **During each forward/backward pass:** reconstruct the necessary weights temporarily; gradients propagate through computation, but the stored codes/scales remain fixed.
# - **Trainable:** only $A,B$.
#
# The code below is a readable **NF4 educational implementation**. It uses the fixed 16-level NF4 codebook (values shown to three decimal places). It is not intended to reproduce the throughput or memory scheduling of a production 4-bit kernel.

# %%
# NF4 reconstruction levels, using their more precise published values.
# These 16 fixed levels correspond to the 16 possible four-bit codes.
NF4_LEVELS = [
    -1.0, -0.6961928, -0.5250731, -0.3949175,
    -0.2844414, -0.1847734, -0.0910500, 0.0,
     0.0795803, 0.1609302, 0.2461123, 0.3379152,
     0.4407098, 0.5626170, 0.7229568, 1.0,
]

class NF4Weight(nn.Module):
    """Store a frozen weight tensor as packed 4-bit codes + block scales."""
    def __init__(self, original_weight, block_size=64):
        super().__init__()
        values = original_weight.detach().float().reshape(-1).cpu()
        self.shape = tuple(original_weight.shape)
        self.num_values = values.numel()
        self.block_size = block_size
        self.register_buffer("codebook", torch.tensor(NF4_LEVELS, dtype=torch.float32))

        # Pad to a full number of blocks; padding is discarded on reconstruction.
        padding = (-values.numel()) % block_size
        if padding:
            values = F.pad(values, (0, padding))
        blocks = values.reshape(-1, block_size)

        # One scale per block: largest absolute weight in that block.
        scales = blocks.abs().amax(dim=1).clamp(min=1e-8)
        normalised = blocks / scales[:, None]

        # Find the closest one of the 16 NF4 codebook levels for each value.
        codes = (normalised[..., None] - self.codebook).abs().argmin(dim=-1)
        codes = codes.to(torch.uint8).reshape(-1)

        # Pack TWO 4-bit codes into ONE uint8 byte (high and low nibble).
        packed = codes[0::2] | (codes[1::2] << 4)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales)

    def dequantise(self, dtype=torch.float32):
        """Temporarily reconstruct approximate floating-point weights."""
        low = self.packed & 15
        high = self.packed >> 4
        codes = torch.stack([low, high], dim=-1).reshape(-1).long()
        values = self.codebook[codes]
        # Repeat the stored scale for all entries within its block.
        values = values * self.scales.repeat_interleave(self.block_size)
        return values[:self.num_values].reshape(self.shape).to(dtype=dtype)

    def storage_bytes(self):
        # Packed codes use exactly 4 bits/value, plus scale metadata.
        return (self.packed.numel() * self.packed.element_size()
                + self.scales.numel() * self.scales.element_size()
                + self.codebook.numel() * self.codebook.element_size())


class NF4Linear(nn.Module):
    """A frozen linear layer whose large weight matrix is stored in NF4."""
    def __init__(self, linear):
        super().__init__()
        self.weight_nf4 = NF4Weight(linear.weight)
        if linear.bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", linear.bias.detach().clone())

    def forward(self, u):
        W_tilde = self.weight_nf4.dequantise(dtype=u.dtype)
        return F.linear(u, W_tilde, self.bias)


class NF4Embedding(nn.Module):
    """A frozen token/position embedding table stored with NF4 codes."""
    def __init__(self, embedding):
        super().__init__()
        self.weight_nf4 = NF4Weight(embedding.weight)

    def forward(self, ids):
        W_tilde = self.weight_nf4.dequantise()
        return F.embedding(ids, W_tilde)


class QLoRALinear(nn.Module):
    """Frozen NF4 base matrix + trainable LoRA A,B."""
    def __init__(self, linear, r=4, alpha=4):
        super().__init__()
        self.weight_nf4 = NF4Weight(linear.weight)
        self.r, self.alpha = r, alpha
        d_out, d_in = linear.weight.shape
        assert linear.bias is None
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.02)
        self.B = nn.Parameter(torch.zeros(d_out, r))

    def forward(self, u):
        # Dequantisation is repeated as needed during computation.
        W_tilde = self.weight_nf4.dequantise(dtype=u.dtype)
        base_output = F.linear(u, W_tilde)
        adapter_output = F.linear(F.linear(u, self.A), self.B)
        return base_output + (self.alpha / self.r) * adapter_output


def make_qlora_model(frozen_base, r=4, alpha=None):
    """Quantise base embeddings/linear layers; adapt the first value projection."""
    if alpha is None:
        alpha = r
    model = freeze_model(copy.deepcopy(frozen_base))

    def convert(module, prefix=""):
        for name, child in list(module.named_children()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if path == "blocks.0.v_proj":
                    replacement = QLoRALinear(child, r=r, alpha=alpha)
                else:
                    replacement = NF4Linear(child)
                setattr(module, name, replacement)
            elif isinstance(child, nn.Embedding):
                setattr(module, name, NF4Embedding(child))
            else:
                convert(child, path)

    convert(model)
    # LayerNorm weights are left in floating-point; all quantised layers frozen.
    return model.to(device)

# %% [markdown]
# ## A7. QLoRA: inspect storage and train only adapters

# %%
set_seed()
qlora_model = make_qlora_model(base_model, r=4, alpha=4)
qlora_layer = qlora_model.blocks[0].v_proj

# The original W0 matrix is NOT kept inside this QLoRA layer.
# Its packed four-bit codes and their block scales are stored instead.
print("Packed NF4 codes (bytes):", qlora_layer.weight_nf4.packed.numel())
print("Scale values:", qlora_layer.weight_nf4.scales.numel())
print("Adapted matrix shape:", qlora_layer.weight_nf4.shape)
print("Trainable parameters:", trainable_parameters(qlora_model))

assert trainable_parameters(qlora_model) == qlora_layer.A.numel() + qlora_layer.B.numel()
assert qlora_layer.weight_nf4.packed.dtype == torch.uint8

# Demonstrate that the dequantised matrix has the same dimensions as W0.
W_tilde = qlora_layer.weight_nf4.dequantise()
print("Temporary reconstructed shape:", tuple(W_tilde.shape))
print("Base W0 shape:", tuple(base_model.blocks[0].v_proj.weight.shape))
assert W_tilde.shape == base_model.blocks[0].v_proj.weight.shape

# All NF4 codes/scales must stay fixed during adapter training.
codes_before = qlora_layer.weight_nf4.packed.detach().clone()
scales_before = qlora_layer.weight_nf4.scales.detach().clone()
B_before = qlora_layer.B.detach().clone()

qlora_before = response_only_loss(qlora_model, adapt_x, adapt_y).item()
qlora_history = fit_adaptation(qlora_model, adapt_x, adapt_y, steps=150, lr=0.08)
qlora_after = response_only_loss(qlora_model, adapt_x, adapt_y).item()
qlora_test_loss = response_only_loss(qlora_model, test_x, test_adapt_y).item()

assert torch.equal(codes_before, qlora_layer.weight_nf4.packed)
assert torch.equal(scales_before, qlora_layer.weight_nf4.scales)
assert not torch.equal(B_before, qlora_layer.B.detach())
print(f"QLoRA train NLL: {qlora_before:.3f} -> {qlora_after:.3f}")
print(f"QLoRA held-out NLL: {qlora_test_loss:.3f}")
print("NF4 codes and scales unchanged: True | LoRA B changed: True")

# %% [markdown]
# ## A8. Compare the adaptation mechanisms, not just their scores
#
# The *held-out response NLL* is a measure of how well a method predicts the demonstrated response. Do not interpret differences on this synthetic task as a universal ranking of the methods. The key distinction is **what gets updated** and **what is stored**.

# %%
# Each method uses the same frozen base starting point and target examples.
comparison = pd.DataFrame([
    {"Method": "Frozen base", "Trainable parameters": 0,
     "Held-out target NLL": response_only_loss(base_model, test_x, test_adapt_y).item(),
     "What changes": "nothing"},
    {"Method": "Prompt tuning", "Trainable parameters": trainable_parameters(prompt_model),
     "Held-out target NLL": prompt_test_loss, "What changes": "P only"},
    {"Method": "LoRA", "Trainable parameters": trainable_parameters(lora_model),
     "Held-out target NLL": lora_test_loss, "What changes": "A,B; W0 frozen"},
    {"Method": "QLoRA", "Trainable parameters": trainable_parameters(qlora_model),
     "Held-out target NLL": qlora_test_loss, "What changes": "A,B; NF4 base frozen"},
])
print(comparison.to_string(index=False, formatters={"Held-out target NLL": "{:.3f}".format}))

# This plot compares teacher-forced NLL on the same held-out pairs.
fig, ax = plt.subplots(figsize=(7.0, 3.2))
ax.bar(comparison["Method"], comparison["Held-out target NLL"])
ax.set_ylabel("Held-out response NLL (lower is better)")
ax.set_title("Illustrative adaptation comparison")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# Ideal raw weight-storage calculation (decimal GB; excludes metadata).
parameters = 7_000_000_000
print("7B frozen weights as BF16:", parameters * 2 / 1e9, "GB")
print("7B frozen weights as ideal packed 4-bit:", parameters * 0.5 / 1e9, "GB")

# %% [markdown]
# ---
# # Part B — Student exercises
#
# Complete the TODO cells using the guided examples as a reference. The solution notebook contains completed code, numerical checks and brief explanations.

# %% [markdown]
# ## Task B1 — Response-only SFT loss
#
#
# The prompt-tuning objective is $\mathcal L_{\mathrm{PT}}(P;x,y)=-\sum_j\log p_{\theta_0}(y_j\mid H,y_{<j})$. Use the following **three-token** response (omit EOS for this numerical exercise):
#
# | Target token | Initial soft prompt | Trained soft prompt |
# |---|---:|---:|
# | `It` | 0.40 | 0.80 |
# | `is` | 0.50 | 0.75 |
# | `positive` | 0.60 | 0.90 |
#
# Calculate the two **complete-response probabilities** and the two **summed negative log-likelihoods**. Print results to three decimal places. State why $\theta_0$ can remain unchanged while $\pi_{\theta_0}(y\mid H_{\mathrm{init}})$ and $\pi_{\theta_0}(y\mid H_{\mathrm{trained}})$ differ.

# %%
# TODO: use the product of teacher-forced token probabilities.
initial_probs = [0.40, 0.50, 0.60]
trained_probs = [0.80, 0.75, 0.90]

# prob_H_init = ...
# prob_H_trained = ...
# loss_initial = ...
# loss_trained = ...
# YOUR CODE HERE

# %% [markdown]
# ## Task B2 — Prompt length and frozen parameters
#
#
# Create a fresh prompt-tuned model with **$m=6$** virtual tokens, then: (i) print the shape of $P$, (ii) print the shape of $H=[P;E(x)]$ for one input, (iii) verify that the frozen base has zero trainable parameters, and (iv) optimise only $P$ for 50 steps on `adapt_x, adapt_y`.
#
# Compare NLL before and after. For a larger prompt also compute $m\,d$ for $m=20,d=4096$.

# %%
# TODO: use PromptTunedLM(base_model, m=6).
# Verify P.shape, H.shape, base trainable count and response_only_loss.
# Run fit_adaptation(..., steps=50, lr=0.08) and print before/after.
# YOUR CODE HERE

# %% [markdown]
# ## Task B3 — LoRA dimensions, parameters and matrix product
#
#
# For one pretrained matrix $W_0\in\mathbb R^{4096\times4096}$ and rank $r=8$, calculate the shapes of $A$, $B$ and $BA$, then compute $N_{\mathrm{full}}$, $N_{\mathrm{LoRA}}$ and the **percentage** of full-matrix parameters trained by LoRA. Use $N_{\mathrm{LoRA}}=r d_{\mathrm{in}}+d_{\mathrm{out}}r$.

# %%
# TODO: fill in the matrix dimensions and parameter counts.
d_in, d_out, r = 4096, 4096, 8
# shape_A = ...
# shape_B = ...
# shape_BA = ...
# n_full = ...
# n_lora = ...
# percentage = ...
# YOUR CODE HERE

# %% [markdown]
# ## Task B4 — LoRA gradients and frozen pretrained weights
#
#
# Create a fresh rank-2 LoRA model. Compute one loss and call `.backward()` **before any optimiser step**. Check which tensors receive gradients and verify that the base $W_0$ is not updated. Explain why $B$ may have a nonzero gradient at the first step while $A$ initially has a zero gradient (recall the common initialisation $B=0$).

# %%
# TODO: create make_lora_model(base_model, r=2, alpha=2).
# Use response_only_loss(model, adapt_x, adapt_y).backward().
# Inspect A.grad, B.grad and W0.requires_grad (W0 is a buffer).
# YOUR CODE HERE

# %% [markdown]
# ## Task B5 — LoRA rank comparison
#
#
# Train fresh LoRA adapters at ranks **1, 2 and 4** for 60 steps each. Keep the seed, adaptation examples, learning rate and $\alpha/r=1$ unchanged. Record trainable-parameter count and **held-out response NLL** in a pandas DataFrame.
#
# Does increasing rank always guarantee a lower held-out loss? Explain briefly.

# %%
# TODO: for r in [1, 2, 4], make a fresh LoRA model,
# train it for 60 steps at lr=0.08 and evaluate on test_x/test_adapt_y.
# Keep alpha=r so the scaling factor alpha/r remains 1.
# YOUR CODE HERE

# %% [markdown]
# ## Task B6 — QLoRA storage and reconstruction
#
#
# For **7 billion** frozen base-model weights, calculate the **theoretical raw weight storage** in BF16 and packed 4-bit NF4 (decimal GB). Then inspect the educational quantised layer `qlora_model.blocks[0].v_proj`: report the number of packed bytes, the number of block scales, and the reconstructed matrix shape.
#
# Explain why the temporary reconstructed matrix does **not** mean the entire base model must remain in floating-point storage.

# %%
# TODO: compute 7B x 2 bytes and 7B x 0.5 byte in decimal GB.
# Inspect qlora_model.blocks[0].v_proj.weight_nf4 and call .dequantise().
# YOUR CODE HERE

# %% [markdown]
# ## Task B7 — Choose an adaptation strategy
#
#
# Choose the most natural method from **prompt tuning, LoRA, QLoRA or full fine-tuning**. Give a one-sentence justification for each.
#
# 1. You want a very small per-task component that changes the LM's input conditioning while all pretrained weights remain frozen.
# 2. You want to modify the internal attention projections, but only a small fraction of parameters may be trained.
# 3. You need low-rank adapters and the frozen 7B base model is too large to store conveniently in BF16.
# 4. GPU memory is sufficient and you intentionally want to update all pretrained model parameters.

# %%
# TODO: write your answers as Python strings; give one reason each.
# choices = {1: "...", 2: "...", 3: "...", 4: "..."}
# YOUR CODE HERE

# %% [markdown]
# ---
# # Wrap-up: Key equations
#
# **Prompt tuning** (the only trainable object is $P$):
#
# $$P\in\mathbb R^{m\times d},\quad H=[P;E(x)],\quad
# \mathcal L_{\mathrm{PT}}(P;x,y)=-\sum_j\log p_{\theta_0}(y_j\mid H,y_{<j}).$$
#
# **LoRA** (train only $A,B$):
#
# $$A\in\mathbb R^{r\times d_{\mathrm{in}}},\quad
# B\in\mathbb R^{d_{\mathrm{out}}\times r},\quad
# h=W_0u+\frac{\alpha}{r}BAu.$$
#
# **QLoRA** (quantise frozen base weights; train only $A,B$):
#
# $$W_q=\operatorname{quantise}_{\mathrm{NF4}}(W_0),\quad
# \widetilde W_0=\operatorname{dequantise}(W_q),\quad
# h=\widetilde W_0u+\frac{\alpha}{r}BAu.$$
#
# **Remember:** QLoRA's 4-bit representation is for **stored base weights**, not a claim that all mathematical operations happen in 4-bit arithmetic. PEFT reduces optimiser-state and gradient memory, but computations still require activation and temporary buffer memory.

