import torch

from data.processed import ItemData
from data.schemas import SeqBatch
from data.schemas import TokenizedSeqBatch
from einops import rearrange
from modules.utils import eval_mode
from modules.rqvae import RqVae
from typing import List
from typing import Optional
from torch import nn
from torch import Tensor
from torch.utils.data import BatchSampler
from torch.utils.data import DataLoader
from torch.utils.data import SequentialSampler

BATCH_SIZE = 16


class SemanticIdTokenizer(nn.Module):
    """
    Tokenizes a batch of sequences of item features into a batch of sequences of semantic ids.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: List[int],
        codebook_size: int,
        n_layers: int = 3,
        n_cat_feats: int = 18,
        commitment_weight: float = 0.25,
        rqvae_weights_path: Optional[str] = None,
        rqvae_codebook_normalize: bool = False,
        rqvae_sim_vq: bool = False,
    ) -> None:
        super().__init__()

        self.rq_vae = RqVae(
            input_dim=input_dim,
            embed_dim=output_dim,
            hidden_dims=hidden_dims,
            codebook_size=codebook_size,
            codebook_kmeans_init=False,
            codebook_normalize=rqvae_codebook_normalize,
            codebook_sim_vq=rqvae_sim_vq,
            n_layers=n_layers,
            n_cat_features=n_cat_feats,
            commitment_weight=commitment_weight,
        )

        if rqvae_weights_path is not None:
            self.rq_vae.load_pretrained(rqvae_weights_path)

        self.rq_vae.eval()

        self.codebook_size = codebook_size
        self.n_layers = n_layers
        self.reset()

    def reset(self):
        self.cached_ids = None

    @property
    def sem_ids_dim(self):
        return self.n_layers + 1

    @torch.no_grad
    @eval_mode
    def precompute_corpus_ids(self, movie_dataset: ItemData) -> Tensor:
        chunks = []
        sampler = BatchSampler(
            SequentialSampler(range(len(movie_dataset))),
            batch_size=512,
            drop_last=False,
        )
        dataloader = DataLoader(
            movie_dataset,
            sampler=sampler,
            shuffle=False,
            collate_fn=lambda batch: batch[0],
        )
        for batch in dataloader:
            # Always encode the current features, even when rebuilding a cache.
            x = batch.x.to(self.rq_vae.device)
            chunks.append(self.rq_vae.get_semantic_ids(x).sem_ids)

        codes = torch.cat(chunks)
        # Stable grouping preserves corpus order within each full semantic ID.
        # Its zero-based rank counts earlier matches without a pairwise matrix.
        _, group, counts = torch.unique(
            codes, dim=0, return_inverse=True, return_counts=True
        )
        order = torch.argsort(group, stable=True)
        starts = counts.cumsum(0) - counts
        ranks = torch.empty_like(group)
        ranks[order] = torch.arange(len(codes), device=codes.device) - starts[group[order]]
        self.cached_ids = torch.cat([codes, ranks[:, None]], dim=1)

        return self.cached_ids

    def _tokenize_seq_batch_from_cached(
        self, ids: Tensor, *, allow_padding: bool = False
    ) -> Tensor:
        if self.cached_ids is None:
            raise RuntimeError(
                "Corpus IDs must be precomputed before tokenizing sequences."
            )
        if ids.ndim != 2:
            raise ValueError(
                f"Expected a 2-D item-ID tensor, received shape {ids.shape}."
            )

        if (ids < -1).any() or ((ids == -1).any() and not allow_padding):
            raise IndexError(
                "Item IDs must be non-negative; -1 is accepted only as history padding."
            )

        valid_ids = ids[ids >= 0]
        if valid_ids.numel() and valid_ids.max() >= self.cached_ids.shape[0]:
            raise IndexError(
                "An item ID is outside the precomputed corpus-ID cache. "
                "Rebuild the cache from the same complete item dataset used by the "
                "sequence dataset."
            )
        return rearrange(
            self.cached_ids[ids.flatten(), :], "(b n) d -> b (n d)", n=ids.shape[1]
        )

    @torch.no_grad
    @eval_mode
    def forward(self, batch: SeqBatch) -> TokenizedSeqBatch:
        if self.cached_ids is None:
            B, N = batch.ids.shape
            sem_ids = self.rq_vae.get_semantic_ids(batch.x).sem_ids
            D = sem_ids.shape[-1]
            seq_mask, sem_ids_fut = None, None
        else:
            B, N = batch.ids.shape
            _, D = self.cached_ids.shape
            sem_ids = self._tokenize_seq_batch_from_cached(
                batch.ids, allow_padding=True
            )
            seq_mask = batch.seq_mask.repeat_interleave(D, dim=1)
            sem_ids[~seq_mask] = -1

            sem_ids_fut = self._tokenize_seq_batch_from_cached(batch.ids_fut)

        token_type_ids = torch.arange(D, device=sem_ids.device).repeat(B, N)
        token_type_ids_fut = torch.arange(D, device=sem_ids.device).repeat(B, 1)
        return TokenizedSeqBatch(
            user_ids=batch.user_ids,
            sem_ids=sem_ids,
            sem_ids_fut=sem_ids_fut,
            seq_mask=seq_mask,
            token_type_ids=token_type_ids,
            token_type_ids_fut=token_type_ids_fut,
        )
