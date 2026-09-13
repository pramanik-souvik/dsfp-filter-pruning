"""
DSFP Fixed Core — addresses all reviewer concerns:

Fix 1 (R2.1 / R3.2): Structural pruning replaces weight zeroing.
    Filters are physically removed; new Conv2d layers are built with
    reduced channel counts, with downstream layers adjusted accordingly.

Fix 2 (R2.2): Fusion score now combines weighted individual magnitudes
    with the differential term as a regulariser, so a consistently
    important filter scores high regardless of cross-metric agreement.

Fix 3 (R2.3): All three metrics are normalised to [0, 1] per-layer
    before any arithmetic, preventing the KL term from dominating.

Fix 4 (R3.1): The KL-like term is renamed 'activation_deviation' and
    described accurately as a within-batch activation deviation score.

Fix 5 (R2.6 / R3.4): count_parameters() and compute_flops() operate
    on the actual (pruned) architecture via thop.profile(), not via
    sparsity-ratio scaling which was wrong for structural pruning.
"""

import copy
import random
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from thop import profile


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helpers  (Fix 5: correct parameter / FLOP counting)
# ─────────────────────────────────────────────────────────────────────────────

def compute_accuracy(model, dataloader, device="cuda"):
    model.to(device).eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


def count_parameters(model):
    """Count *all* parameters in the pruned architecture (not non-zero weights)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_filters(model):
    """Count total Conv2d output channels (filters) in the model."""
    return sum(
        m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d)
    )


def compute_flops(model, input_size=(1, 3, 32, 32), device="cuda"):
    """
    Compute FLOPs using thop on the *actual* (possibly structurally pruned)
    model.  The old approach multiplied total FLOPs by a sparsity ratio,
    which was only correct for unstructured pruning (Fix 5).
    """
    model.to(device).eval()
    dummy = torch.randn(input_size, device=device)
    flops, _ = profile(model, inputs=(dummy,), verbose=False)
    return flops / 1e6   # return MFLOPs


# ─────────────────────────────────────────────────────────────────────────────
# DSFP importance scoring  (Fix 2, 3, 4)
# ─────────────────────────────────────────────────────────────────────────────

def _normalize(x, eps=1e-8):
    """Min-max normalise a 1-D tensor to [0, 1]."""
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + eps)


def compute_dsfp_importance(model, dataloader, device="cuda",
                             alpha=0.4, beta=0.4, gamma=0.2, lam=0.3):
    """
    Compute per-filter DSFP importance scores using one mini-batch.

    Returns
    -------
    dict[layer_name -> np.ndarray of shape (out_channels,)]

    The score for filter i in layer l is:

        score_i = alpha * G_i  +  beta * T_i  +  gamma * D_i
                  + lam * [exp(|G_i - T_i|) + exp(|T_i - D_i|)
                           + 0.5 * exp(|G_i - D_i|)]

    where G, T, D are each normalised to [0,1] within the layer before
    any arithmetic (Fix 3).  The base weighted sum ensures a consistently
    important filter scores high (Fix 2).  D is the within-batch
    activation deviation score, not KL divergence in the strict sense
    (Fix 4).
    """
    model.to(device)
    model.eval()

    activations, gradients = {}, {}

    def fwd_hook(name, module, inp, out):
        activations[name] = out.detach().clone()

    def bwd_hook(name, module, grad_in, grad_out):
        gradients[name] = grad_out[0].detach().clone()

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(partial(fwd_hook, name)))
            # register_backward_hook is deprecated and unreliable for modules
            # with multiple inputs/outputs; register_full_backward_hook is the
            # correct replacement.
            hooks.append(module.register_full_backward_hook(partial(bwd_hook, name)))

    images, labels = next(iter(dataloader))
    images, labels = images.to(device), labels.to(device)
    loss = F.cross_entropy(model(images), labels)
    loss.backward()

    for h in hooks:
        h.remove()

    param_dict = dict(model.named_parameters())
    importance = {}

    for name, activation in activations.items():
        if name not in gradients:
            continue
        grad = gradients[name]

        # ── Gradient sensitivity (mean |∂L/∂A| per filter) ──────────────────
        G = grad.abs().mean(dim=(0, 2, 3))          # shape: (C_out,)

        # ── Taylor expansion score ────────────────────────────────────────────
        # (grad · ||W||₂) averaged over batch and spatial dims
        weight = param_dict[f"{name}.weight"]
        T = (grad.mean(dim=(2, 3)) * weight.norm(p=2, dim=(1, 2, 3))
             ).abs().mean(dim=0)                     # shape: (C_out,)

        # ── Within-batch activation deviation score ───────────────────────────
        # How much does each filter's per-sample activation distribution
        # diverge from the batch-mean activation distribution?
        # (Fix 4: renamed from kl_divergence; is an approximation computed
        #  from a single mini-batch, not a true population KL divergence.)
        act_prob = F.softmax(activation, dim=1)
        mean_act = activation.mean(dim=(2, 3), keepdim=True)
        mean_prob = F.softmax(mean_act, dim=1).clamp(min=1e-10)
        D = F.kl_div(
            mean_prob.log(), act_prob, reduction="none"
        ).sum(dim=(0, 2, 3))                         # shape: (C_out,)

        # ── Normalise each metric to [0, 1] within this layer (Fix 3) ────────
        G_n = _normalize(G)
        T_n = _normalize(T)
        D_n = _normalize(D)

        # ── Fused score (Fix 2) ───────────────────────────────────────────────
        diff_term = (
            torch.exp(torch.abs(G_n - T_n))
            + torch.exp(torch.abs(T_n - D_n))
            + 0.5 * torch.exp(torch.abs(G_n - D_n))
        )
        score = alpha * G_n + beta * T_n + gamma * D_n + lam * diff_term

        importance[name] = score.detach().cpu().numpy()

    return importance


# ─────────────────────────────────────────────────────────────────────────────
# Structural pruning  (Fix 1)
# ─────────────────────────────────────────────────────────────────────────────

def _prune_conv_layer(conv_layer, keep_indices, next_conv=None, bn_layer=None):
    """
    Return a new nn.Conv2d with only `keep_indices` output filters retained,
    adjusting the following Conv2d's in_channels and any interleaved BN.
    """
    n_keep = len(keep_indices)
    new_conv = nn.Conv2d(
        in_channels=conv_layer.in_channels,
        out_channels=n_keep,
        kernel_size=conv_layer.kernel_size,
        stride=conv_layer.stride,
        padding=conv_layer.padding,
        dilation=conv_layer.dilation,
        groups=conv_layer.groups,
        bias=conv_layer.bias is not None,
    )
    new_conv.weight.data = conv_layer.weight.data[keep_indices].clone()
    if conv_layer.bias is not None:
        new_conv.bias.data = conv_layer.bias.data[keep_indices].clone()

    # Fix the BatchNorm that follows this conv (same channel count)
    if bn_layer is not None and isinstance(bn_layer, nn.BatchNorm2d):
        new_bn = nn.BatchNorm2d(n_keep)
        new_bn.weight.data = bn_layer.weight.data[keep_indices].clone()
        new_bn.bias.data = bn_layer.bias.data[keep_indices].clone()
        new_bn.running_mean = bn_layer.running_mean[keep_indices].clone()
        new_bn.running_var = bn_layer.running_var[keep_indices].clone()
    else:
        new_bn = None

    # Fix the Conv2d that reads this layer's output (adjust in_channels)
    if next_conv is not None and isinstance(next_conv, nn.Conv2d):
        new_next = nn.Conv2d(
            in_channels=n_keep,
            out_channels=next_conv.out_channels,
            kernel_size=next_conv.kernel_size,
            stride=next_conv.stride,
            padding=next_conv.padding,
            dilation=next_conv.dilation,
            groups=next_conv.groups,
            bias=next_conv.bias is not None,
        )
        new_next.weight.data = next_conv.weight.data[:, keep_indices, :, :].clone()
        if next_conv.bias is not None:
            new_next.bias.data = next_conv.bias.data.clone()
    else:
        new_next = None

    return new_conv, new_bn, new_next


def rebuild_features_sequential(original_features, pruning_plan):
    """
    Rebuild model.features as a new nn.Sequential after structural pruning.

    Parameters
    ----------
    original_features : nn.Sequential
        The original model.features block.
    pruning_plan : dict[int -> list[int]]
        Maps the index of a Conv2d *within features* to the list of filter
        indices to KEEP.

    Returns
    -------
    nn.Sequential
    """
    layers = list(original_features.children())
    n = len(layers)

    # Find Conv2d positions in the sequential
    conv_positions = [i for i, l in enumerate(layers) if isinstance(l, nn.Conv2d)]

    # Work a copy so we can patch in place by position
    new_layers = list(layers)

    for pos_idx, layer_pos in enumerate(conv_positions):
        if layer_pos not in pruning_plan:
            continue

        keep = pruning_plan[layer_pos]
        conv = new_layers[layer_pos]

        # Find adjacent BN (if any, immediately after)
        bn = None
        if layer_pos + 1 < n and isinstance(new_layers[layer_pos + 1], nn.BatchNorm2d):
            bn = new_layers[layer_pos + 1]

        # Find next Conv2d (may be several positions ahead)
        next_conv_pos = None
        for j in conv_positions[pos_idx + 1:]:
            next_conv_pos = j
            break

        next_conv = new_layers[next_conv_pos] if next_conv_pos is not None else None

        new_conv, new_bn, new_next = _prune_conv_layer(conv, keep, next_conv, bn)

        new_layers[layer_pos] = new_conv
        if new_bn is not None:
            new_layers[layer_pos + 1] = new_bn
        if new_next is not None and next_conv_pos is not None:
            new_layers[next_conv_pos] = new_next

    return nn.Sequential(*new_layers)


def _rebuild_first_linear(pruned_model, keep_indices, orig_out_channels,
                           input_size=(1, 3, 32, 32), device="cuda"):
    """
    After the LAST Conv2d in .features is pruned, the layer immediately
    after flatten (classifier's first nn.Linear) still expects the ORIGINAL
    number of input features, causing:
        RuntimeError: mat1 and mat2 shapes cannot be multiplied (...)
    This rebuilds that Linear layer to match the pruned channel count.

    Works for both:
      - VGG-style: avgpool -> (1,1) spatial, so 1 feature per channel.
      - AlexNet-style: no avgpool, so each channel contributes S = H*W
        features, laid out contiguously per channel in the flatten order
        (NCHW flatten => index = c*S + h*W + w).
    """
    # Probe the (already-pruned) features block to get the current spatial
    # size feeding into the classifier — pruning channels never changes H, W.
    pruned_model.eval()
    with torch.no_grad():
        probe = torch.zeros(input_size, device=device)
        out = pruned_model.features(probe)
        if hasattr(pruned_model, "avgpool"):
            out = pruned_model.avgpool(out)
        _, C_new, H, W = out.shape
    S = H * W
    assert C_new == len(keep_indices), (
        f"Pruned feature channel count ({C_new}) doesn't match keep_indices "
        f"({len(keep_indices)}) — the last conv layer's pruning didn't "
        f"apply as expected."
    )

    # Find the classifier's first nn.Linear (in traversal order).
    classifier = pruned_model.classifier
    linear_pos = None
    for pos, m in enumerate(classifier):
        if isinstance(m, nn.Linear):
            linear_pos = pos
            break
    if linear_pos is None:
        return  # no classifier Linear to fix (shouldn't happen)

    old_linear = classifier[linear_pos]
    expected_old_in = orig_out_channels * S
    if old_linear.in_features != expected_old_in:
        # Nothing to fix — this Linear wasn't sized off the pruned conv.
        return

    new_linear = nn.Linear(len(keep_indices) * S, old_linear.out_features,
                            bias=old_linear.bias is not None)
    with torch.no_grad():
        # Old weight columns are laid out [c0_s0..c0_sS-1, c1_s0.., ...];
        # keep the S-wide contiguous block for every channel we kept.
        blocks = [old_linear.weight.data[:, c * S:(c + 1) * S] for c in keep_indices]
        new_linear.weight.data = torch.cat(blocks, dim=1).clone()
        if old_linear.bias is not None:
            new_linear.bias.data = old_linear.bias.data.clone()

    classifier[linear_pos] = new_linear.to(device)


def structurally_prune_model(model, importance, pruning_rate_fn, device="cuda",
                              input_size=(1, 3, 32, 32)):
    """
    Perform structural pruning on model.features based on DSFP importance scores.

    Parameters
    ----------
    model : nn.Module with a .features nn.Sequential attribute
    importance : dict returned by compute_dsfp_importance()
    pruning_rate_fn : callable(layer_idx) -> float in [0, 1]
        Returns the fraction of filters to REMOVE for each conv layer index.
    device : str
    input_size : tuple
        Used only to probe the post-pruning spatial size for the classifier
        fix below; must match the model's expected input shape.

    Returns
    -------
    Pruned model (deep copy with rebuilt features and, if needed, a
    rebuilt classifier first-layer to match the new channel count).
    """
    pruned = copy.deepcopy(model).to(device)
    features = pruned.features
    layers = list(features.children())

    # Map layer name -> position in features sequential
    conv_positions = {}
    conv_idx = 0
    for pos, layer in enumerate(layers):
        if isinstance(layer, nn.Conv2d):
            conv_positions[conv_idx] = pos
            conv_idx += 1

    last_conv_idx = max(conv_positions) if conv_positions else None
    last_conv_pos = conv_positions.get(last_conv_idx)
    last_conv_orig_channels = (
        layers[last_conv_pos].out_channels if last_conv_pos is not None else None
    )

    # Build pruning plan: {sequential_position -> keep_indices}
    pruning_plan = {}
    named_modules = dict(model.named_modules())

    # Re-derive layer names from the original model (importance keys)
    importance_keys = list(importance.keys())

    for layer_idx, layer_name in enumerate(importance_keys):
        if layer_name not in named_modules:
            continue
        if layer_idx not in conv_positions:
            continue

        scores = importance[layer_name]
        n_filters = len(scores)
        rate = pruning_rate_fn(layer_idx)
        n_prune = int(n_filters * rate)
        n_keep = max(1, n_filters - n_prune)   # always keep at least 1 filter

        keep_indices = np.argsort(scores)[::-1][:n_keep].tolist()
        keep_indices.sort()   # preserve original filter order

        seq_pos = conv_positions[layer_idx]
        pruning_plan[seq_pos] = keep_indices

    pruned.features = rebuild_features_sequential(features, pruning_plan)
    pruned.to(device)

    # Fix (classifier/feature channel mismatch): if the LAST conv layer was
    # pruned, .features now emits fewer channels than the classifier's first
    # Linear layer expects — patch it to match.
    if last_conv_pos is not None and last_conv_pos in pruning_plan:
        _rebuild_first_linear(
            pruned, pruning_plan[last_conv_pos], last_conv_orig_channels,
            input_size=input_size, device=device,
        )

    return pruned


# ─────────────────────────────────────────────────────────────────────────────
# Bandit agent  (unchanged logic, class renamed for consistency)
# ─────────────────────────────────────────────────────────────────────────────

class BanditAgent:
    """
    Epsilon-greedy bandit with a mixing network to adapt per-layer pruning
    rates around a global base rate.
    """

    def __init__(self, num_layers, lr=0.01, gamma=0.99,
                 buffer_size=512, mixing_net_hidden=32, epsilon_decay=0.995,
                 device="cuda"):
        self.num_layers = num_layers
        self.gamma = gamma
        self.buffer_size = buffer_size
        self.epsilon = 1.0
        self.epsilon_decay = epsilon_decay
        # Fix: hardcoding "cuda" here crashed any CPU-only run; respect
        # whatever device the caller actually wants.
        self.device = device

        self.q_table = {i: random.uniform(10, 90) for i in range(num_layers)}
        self.replay_buffer = []

        self.mixing_net = nn.Sequential(
            nn.Linear(1, mixing_net_hidden),
            nn.ReLU(),
            nn.Linear(mixing_net_hidden, 1),
        ).to(self.device)
        self.optimizer = optim.Adam(self.mixing_net.parameters(), lr=lr)

    def select_action(self, layer_idx, base_rate_pct):
        base_rate_pct = float(np.clip(base_rate_pct, 0, 100))
        if random.random() < self.epsilon:
            lo = max(10, base_rate_pct - 5)
            hi = min(90, base_rate_pct + 5)
            return random.uniform(lo, hi)
        return self.q_table[layer_idx]

    def store_experience(self, state, action, reward):
        if len(self.replay_buffer) >= self.buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((state, action, reward))

    def update_q_values(self):
        if len(self.replay_buffer) < 32:
            return
        batch = random.sample(self.replay_buffer,
                              min(len(self.replay_buffer), 64))
        states, actions, rewards = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).view(-1, 1).to(self.device)

        with torch.no_grad():
            target_q = self.mixing_net(states) + rewards
        current_q = self.mixing_net(states)
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.epsilon = max(self.epsilon * self.epsilon_decay, 0.01)

        ref = torch.tensor([[50.0]], dtype=torch.float32).to(self.device)
        val = float(self.mixing_net(ref).item()) * 100
        for i in range(self.num_layers):
            self.q_table[i] = float(np.clip(val, 10, 90))


# ─────────────────────────────────────────────────────────────────────────────
# Ablation / baseline importance methods (R2.4 / R3.3)
# ─────────────────────────────────────────────────────────────────────────────

def compute_l1_importance(model, **_):
    """L1-norm magnitude pruning baseline."""
    importance = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            importance[name] = (
                module.weight.data.abs().sum(dim=(1, 2, 3)).cpu().numpy()
            )
    return importance


def compute_taylor_importance(model, dataloader, device="cuda", **_):
    """First-order Taylor expansion baseline (Molchanov et al., 2017)."""
    model.to(device).eval()
    activations, gradients = {}, {}

    def fwd(name, m, i, o):
        activations[name] = o.detach().clone()

    def bwd(name, m, gi, go):
        gradients[name] = go[0].detach().clone()

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(partial(fwd, name)))
            hooks.append(m.register_full_backward_hook(partial(bwd, name)))

    images, labels = next(iter(dataloader))
    F.cross_entropy(model(images.to(device)), labels.to(device)).backward()
    for h in hooks:
        h.remove()

    importance = {}
    for name in activations:
        if name not in gradients:
            continue
        act = activations[name]
        grad = gradients[name]
        importance[name] = (act * grad).abs().mean(dim=(0, 2, 3)).detach().cpu().numpy()
    return importance


def compute_random_importance(model, **_):
    """Random pruning baseline."""
    importance = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            importance[name] = np.random.rand(module.out_channels)
    return importance


IMPORTANCE_METHODS = {
    "DSFP":   compute_dsfp_importance,      # proposed method
    "Taylor": compute_taylor_importance,    # Molchanov et al. 2017
    "L1":     compute_l1_importance,        # magnitude baseline
    "Random": compute_random_importance,    # random baseline
}


# ─────────────────────────────────────────────────────────────────────────────
# Main pruning pipeline combining bandit + structural pruning
# ─────────────────────────────────────────────────────────────────────────────

def prune_with_bandit(model, bandit_agent, base_rate_pct,
                      importance_method="DSFP",
                      dataloader=None, device="cuda"):
    """
    Compute importance, ask the bandit for per-layer rates, then apply
    structural pruning (Fix 1).

    Parameters
    ----------
    model            : nn.Module
    bandit_agent     : BanditAgent
    base_rate_pct    : float  — global target pruning % (e.g. 50, 60, 70)
    importance_method: str    — key in IMPORTANCE_METHODS
    dataloader       : DataLoader (required for gradient-based methods)
    device           : str

    Returns
    -------
    Structurally pruned model
    """
    base_rate_pct = float(np.clip(base_rate_pct, 0, 100))
    method_fn = IMPORTANCE_METHODS[importance_method]

    # Compute importance (gradient methods need dataloader)
    needs_grad = importance_method in ("DSFP", "Taylor")
    if needs_grad:
        importance = method_fn(model, dataloader=dataloader, device=device)
    else:
        importance = method_fn(model)

    importance_keys = list(importance.keys())

    def rate_fn(layer_idx):
        rate_pct = bandit_agent.select_action(layer_idx, base_rate_pct)
        rate_pct = float(np.clip(rate_pct, 10, 95))
        return rate_pct / 100.0

    pruned_model = structurally_prune_model(
        model, importance, rate_fn, device=device
    )

    # Update bandit with rewards based on realised compression
    original_params = count_parameters(model)
    pruned_params = count_parameters(pruned_model)
    realised_reduction = 1.0 - pruned_params / original_params

    for layer_idx in range(len(importance_keys)):
        rate_pct = bandit_agent.select_action(layer_idx, base_rate_pct)
        reward = realised_reduction * (
            1.0 - abs(rate_pct - base_rate_pct) / 100.0
        )
        bandit_agent.store_experience([base_rate_pct], rate_pct, reward)

    bandit_agent.update_q_values()
    return pruned_model


# ─────────────────────────────────────────────────────────────────────────────
# Ablation: single-metric and pairwise variants (R2.4 / R3.3)
# ─────────────────────────────────────────────────────────────────────────────

def compute_dsfp_ablation_importance(model, dataloader, device="cuda",
                                     use_G=True, use_T=True, use_D=True,
                                     use_diff=True,
                                     alpha=0.4, beta=0.4, gamma=0.2, lam=0.3):
    """
    Ablation variant: selectively disable metric components.
    Set use_G / use_T / use_D / use_diff to False to exclude each term.
    """
    model.to(device).eval()
    activations, gradients = {}, {}

    def fwd(name, m, i, o):
        activations[name] = o.detach().clone()

    def bwd(name, m, gi, go):
        gradients[name] = go[0].detach().clone()

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(partial(fwd, name)))
            hooks.append(m.register_full_backward_hook(partial(bwd, name)))

    images, labels = next(iter(dataloader))
    F.cross_entropy(model(images.to(device)), labels.to(device)).backward()
    for h in hooks:
        h.remove()

    param_dict = dict(model.named_parameters())
    importance = {}

    for name, activation in activations.items():
        if name not in gradients:
            continue
        grad = gradients[name]
        weight = param_dict[f"{name}.weight"]

        G = _normalize(grad.abs().mean(dim=(0, 2, 3)))
        T = _normalize(
            (grad.mean(dim=(2, 3)) * weight.norm(p=2, dim=(1, 2, 3))).abs().mean(dim=0)
        )
        act_prob = F.softmax(activation, dim=1)
        mean_prob = F.softmax(activation.mean(dim=(2, 3), keepdim=True), dim=1).clamp(1e-10)
        D = _normalize(F.kl_div(mean_prob.log(), act_prob, reduction="none").sum(dim=(0, 2, 3)))

        score = torch.zeros_like(G)
        if use_G:
            score = score + alpha * G
        if use_T:
            score = score + beta * T
        if use_D:
            score = score + gamma * D
        if use_diff:
            diff = (
                torch.exp(torch.abs(G - T)) if (use_G and use_T) else torch.zeros_like(G)
            ) + (
                torch.exp(torch.abs(T - D)) if (use_T and use_D) else torch.zeros_like(G)
            ) + 0.5 * (
                torch.exp(torch.abs(G - D)) if (use_G and use_D) else torch.zeros_like(G)
            )
            score = score + lam * diff

        importance[name] = score.detach().cpu().numpy()

    return importance


ABLATION_CONFIGS = {
    "G only":     dict(use_G=True,  use_T=False, use_D=False, use_diff=False),
    "T only":     dict(use_G=False, use_T=True,  use_D=False, use_diff=False),
    "D only":     dict(use_G=False, use_T=False, use_D=True,  use_diff=False),
    "G + T":      dict(use_G=True,  use_T=True,  use_D=False, use_diff=False),
    "G + D":      dict(use_G=True,  use_T=False, use_D=True,  use_diff=False),
    "T + D":      dict(use_G=False, use_T=True,  use_D=True,  use_diff=False),
    "Full DSFP":  dict(use_G=True,  use_T=True,  use_D=True,  use_diff=True),
}