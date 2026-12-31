from types import SimpleNamespace

import torch

from data.processed import ItemData
from modules.tokenizer.semids import SemanticIdTokenizer


def test_corpus_ids_count_prior_matches_across_batches_and_rebuild(monkeypatch):
    tokenizer = SemanticIdTokenizer(
        input_dim=2, output_dim=2, hidden_dims=[4], codebook_size=32,
        n_layers=2, n_cat_feats=0,
    )
    # Use the input rows as deterministic two-token codes.
    monkeypatch.setattr(
        tokenizer.rq_vae, "get_semantic_ids", lambda x: SimpleNamespace(sem_ids=x.long())
    )
    dataset = ItemData.__new__(ItemData)
    dataset.feature_dim = 2
    rows = torch.arange(513)
    codes = torch.stack([rows // 32, rows % 32], dim=1)
    codes[[3, 511, 512]] = codes[1].clone()
    dataset.item_data = codes.float()

    suffix = torch.zeros(513, 1, dtype=torch.long)
    suffix[[3, 511, 512], 0] = torch.arange(1, 4)
    expected = torch.cat([codes, suffix], dim=1)
    torch.testing.assert_close(tokenizer.precompute_corpus_ids(dataset), expected)

    # Rebuilding must re-encode features even when a cache already exists.
    dataset.item_data = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    rebuilt = tokenizer.precompute_corpus_ids(dataset)
    torch.testing.assert_close(rebuilt, torch.tensor([[1, 0, 0], [1, 0, 1], [0, 1, 0]]))
