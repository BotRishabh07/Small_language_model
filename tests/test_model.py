import torch

from slm.config import PROJECT_ROOT, ModelConfig, load_config
from slm.model import GPT, IGNORE_INDEX


def expected_params(c: ModelConfig) -> int:
    per_layer = 4 * c.d_model**2 + 3 * c.d_model * c.mlp_hidden + 2 * c.d_model  # attn + SwiGLU + 2 norms
    return c.vocab_size * c.d_model + c.n_layer * per_layer + c.d_model  # tied embedding + final norm


def test_tiny_config_is_about_14m_params():
    cfg = load_config(PROJECT_ROOT / "configs" / "tiny.yaml").model
    assert expected_params(cfg) == 13_767_552
    assert GPT(cfg).num_parameters() == expected_params(cfg)


def test_param_count_matches_formula(small_config):
    assert GPT(small_config).num_parameters() == expected_params(small_config)


def test_forward_shapes_and_loss(small_config):
    model = GPT(small_config)
    x = torch.randint(0, small_config.vocab_size, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, small_config.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_ignored_targets_do_not_count(small_config):
    model = GPT(small_config)
    x = torch.randint(0, small_config.vocab_size, (1, 8))
    y = torch.full_like(x, IGNORE_INDEX)
    y[0, -1] = 5
    _, loss_one = model(x, y)
    logits, _ = model(x)
    expected = torch.nn.functional.cross_entropy(logits[0, -1:].float(), torch.tensor([5]))
    assert torch.allclose(loss_one, expected, atol=1e-5)


def test_causality(small_config):
    """Changing future tokens must not change predictions at earlier positions."""
    torch.manual_seed(0)
    model = GPT(small_config).eval()
    a = torch.randint(0, small_config.vocab_size, (1, 20))
    b = a.clone()
    b[0, 10:] = torch.randint(0, small_config.vocab_size, (10,))
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-5)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])


def test_overfits_a_single_batch(small_config):
    torch.manual_seed(0)
    model = GPT(small_config)
    pattern = torch.arange(10, 20).repeat(4)[: small_config.context_length + 1]
    x, y = pattern[:-1].unsqueeze(0).repeat(4, 1), pattern[1:].unsqueeze(0).repeat(4, 1)
    opt = model.configure_optimizer(0.0, 1e-2, (0.9, 0.95), "cpu")
    _, first = model(x, y)
    for _ in range(60):
        _, loss = model(x, y)
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert loss.item() < first.item() * 0.2


def test_generate_respects_max_new_tokens(small_config):
    model = GPT(small_config).eval()
    out = model.generate([1, 2, 3], 7, temperature=0.0)
    assert len(out) == 7


def test_generate_stops_at_stop_token(small_config):
    model = GPT(small_config).eval()
    out = model.generate([1, 2, 3], 10, temperature=0.0, stop_ids=range(small_config.vocab_size))
    assert out == []


def test_generate_seeded_sampling_is_reproducible(small_config):
    model = GPT(small_config).eval()
    kwargs = dict(temperature=1.0, top_p=0.9, repetition_penalty=1.1)
    a = model.generate([1, 2], 12, generator=torch.Generator().manual_seed(42), **kwargs)
    b = model.generate([1, 2], 12, generator=torch.Generator().manual_seed(42), **kwargs)
    assert a == b


def test_generate_handles_prompt_longer_than_context(small_config):
    model = GPT(small_config).eval()
    prompt = list(range(5, 5 + small_config.context_length + 10))
    assert len(model.generate(prompt, 3, temperature=0.0)) == 3
