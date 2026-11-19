import pytest
import torch

from attention import CausalAttention, MultiHeadAttention, MultiHeadAttentionWrapper
from gpt import DummyGPTModel, GPTModel, generate_text_simple


@pytest.fixture
def cfg():
    return {
        "vocab_size": 16,
        "context_length": 4,
        "emb_dim": 4,
        "n_heads": 2,
        "n_layers": 1,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }


@pytest.mark.parametrize("context_len", [1, 4])
@pytest.mark.parametrize(
    "module_type,d_out,kwargs",
    [
        pytest.param(CausalAttention, 4, {}, id="causal"),
        pytest.param(MultiHeadAttention, 4, {"num_heads": 2}, id="multi_head"),
        pytest.param(MultiHeadAttentionWrapper, 2, {"num_heads": 2}, id="wrapper"),
    ],
)
def test_attention_context_limits(context_len, module_type, d_out, kwargs):
    module = module_type(4, d_out, context_len, dropout=0.0, **kwargs)
    for num_tokens in sorted({1, context_len}):
        output = module(torch.randn(2, num_tokens, 4))
        assert output.shape == (2, num_tokens, 4)

    with pytest.raises(
        ValueError,
        match=f"Sequence length {context_len + 1} exceeds context length {context_len}",
    ):
        module(torch.randn(2, context_len + 1, 4))


@pytest.mark.parametrize("context_len", [1, 4])
@pytest.mark.parametrize("model_type", [GPTModel, DummyGPTModel])
def test_model_context_limits(cfg, context_len, model_type):
    cfg["context_length"] = context_len
    model = model_type(cfg)
    for num_tokens in sorted({1, context_len}):
        output = model(torch.zeros(2, num_tokens, dtype=torch.long))
        assert output.shape == (2, num_tokens, 16)

    with pytest.raises(
        ValueError,
        match=f"Sequence length {context_len + 1} exceeds context length {context_len}",
    ):
        model(torch.zeros(2, context_len + 1, dtype=torch.long))


@pytest.mark.parametrize(
    "context_length,message",
    [
        (-1, "context_length must be positive"),
        (0, "context_length must be positive"),
        (5, "Generation context length 5 exceeds model context length 4"),
    ],
)
def test_generation_rejects_invalid_context_length(cfg, context_length, message):
    model = GPTModel(cfg).eval()
    prompt = torch.zeros(1, 6, dtype=torch.long)

    with pytest.raises(ValueError, match=message):
        generate_text_simple(model, prompt, 1, context_length)


@pytest.mark.parametrize("context_length", [1, 3, 4])
def test_generation_crops_to_context_length(cfg, context_length):
    model = GPTModel(cfg).eval()
    prompt = torch.zeros(1, 6, dtype=torch.long)

    output = generate_text_simple(model, prompt, 2, context_length)

    assert output.shape == (1, 8)
    assert torch.equal(output[:, :6], prompt)
