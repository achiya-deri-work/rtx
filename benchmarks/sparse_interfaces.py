"""Non-residual byte encoder interfaces. All projections are ordinary BF16 linears."""

import math

import torch
import torch.nn.functional as F
from torch import nn

# Input transformation, output transformation after final RMSNorm, tied classifier.
ARMS = {
    "C": ("none", "none", True),
    "E": ("linear", "linear", True),
    "F": ("norm_linear", "linear", True),
    "G": ("norm_swiglu", "linear", True),
    "H": ("linear", "swiglu", True),
    "I": ("norm_swiglu", "swiglu", True),
    "J": ("none", "none", False),
}
HEAD_ROWS = 10240
# RMS of a zero-mean std=.02 normal truncated at two standard deviations.
EMBED_RMS = 0.017592513
# E[SiLU(Z)^2] for a standard normal Z.
SILU_SECOND = 0.35577552


class SwiGLU(nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        # Use independent, reproducible draws per end even when the other end changes.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.gate_up = nn.Linear(width, 2 * width, bias=False, dtype=torch.bfloat16)
            self.down = nn.Linear(width, width, bias=False, dtype=torch.bfloat16)
            nn.init.normal_(self.gate_up.weight, std=1 / math.sqrt(width))
            nn.init.normal_(self.down.weight, std=1 / math.sqrt(width * SILU_SECOND))

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down((F.silu(gate.float()) * up.float()).bfloat16())


class NormalizedInput(nn.Module):
    def __init__(self, width, projection):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.projection = projection

    def forward(self, table):
        # Match embedding scale without tiny AdamW master weights.
        normalized = self.norm(table.float()).bfloat16()
        return (self.projection(normalized).float() * EMBED_RMS).bfloat16()


def projections(arm, width, seed, identity_linear):
    incoming, outgoing, _ = ARMS[arm]
    left = nn.Identity()
    right = nn.Identity()
    if incoming == "linear":
        left = identity_linear()
    elif incoming.startswith("norm_"):
        projection = identity_linear() if incoming == "norm_linear" else SwiGLU(width, seed + 10000)
        left = NormalizedInput(width, projection)
    if outgoing == "linear":
        right = identity_linear()
    elif outgoing == "swiglu":
        right = SwiGLU(width, seed + 20000)
    return left, right


def supervised_batch(batch, rows=HEAD_ROWS):
    """Pack on the host before graph replay. Preserve every label, including random replacements."""
    ids, labels, pos, cu = batch
    index = torch.where(labels != -100)[0]
    count = index.numel()
    if not 0 < count <= rows:
        raise ValueError(f"{count} supervised positions for {rows} slots")
    return (ids, F.pad(labels[index], (0, rows-count), value=-100), pos,
            F.pad(index, (0, rows-count)), cu)


@torch.enable_grad()
def probe(model, batch):
    """Separate the two vocabulary gradients on the fixed validation probe."""
    ids, labels, pos, cu = (t.cuda() for t in batch)
    table = model.input_table()
    x = F.embedding(ids, table.float()).bfloat16()
    encoded = model.encode(x, ids, pos, cu)
    z = model.norm(encoded.float()).bfloat16()
    h = model.output_proj(z)
    # Detaching just this edge isolates the classifier contribution in the tied arms.
    classifier = model.classifier_weight().detach().requires_grad_()
    loss = F.cross_entropy(F.linear(h, classifier.bfloat16()).float(), labels)
    gi, gx, gz, gh, go = torch.autograd.grad(loss, (model.embed.weight, x, z, h, classifier))
    sv = torch.linalg.svdvals(table.detach().float().cpu())
    result = {
        "input_rms": table.float().square().mean().sqrt().item(),
        "output_rms": h.float().square().mean().sqrt().item(),
        "input_embedding_grad": gi.norm().item(),
        "input_hidden_grad": gx.float().norm().item(),
        "output_hidden_grad": gz.float().norm().item(),
        "output_classifier_input_grad": gh.float().norm().item(),
        "classifier_grad": go.norm().item(),
        "vocab_grad_cosine": F.cosine_similarity(gi[:go.size(0)].flatten(), go.flatten(), dim=0).item(),
        "singular_values": sv.tolist(),
        "stable_rank": (sv.square().sum() / sv[0].square()).item(),
    }
    return {"interface/" + k: v for k, v in result.items()}
