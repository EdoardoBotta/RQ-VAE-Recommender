import torch

from modules.quantize import Quantize
from modules.quantize import QuantizeForwardMode


def test_load_state_dict_preserves_codebook_with_kmeans_init():
    torch.manual_seed(0)
    src = Quantize(
        embed_dim=8,
        n_embed=4,
        do_kmeans_init=True,
        forward_mode=QuantizeForwardMode.STE,
    )
    init_x = torch.randn(16, 8)
    _ = src(init_x, temperature=0.5)
    expected_weight = src.embedding.weight.detach().clone()
    state_dict = src.state_dict()

    dst = Quantize(
        embed_dim=8,
        n_embed=4,
        do_kmeans_init=True,
        forward_mode=QuantizeForwardMode.STE,
    )
    dst.load_state_dict(state_dict)
    assert dst.kmeans_initted is True

    probe_x = torch.randn(16, 8) * 10.0 + 5.0
    _ = dst(probe_x, temperature=0.5)
    assert torch.equal(dst.embedding.weight, expected_weight)
