import hashlib
import json
import numpy as np
import pandas as pd
import polars as pl
import torch
from data.schemas import FUT_SUFFIX
from sentence_transformers import SentenceTransformer
from typing import List


class PreprocessingMixin:
    def _configure_text_encoder(
        self,
        item_text_encoder="sentence-transformers/sentence-t5-xxl",
        item_text_encoder_revision=None,
        item_text_batch_size=2,
        item_text_device=None,
    ):
        if item_text_batch_size < 1:
            raise ValueError("item_text_batch_size must be positive.")
        self.item_text_encoder = item_text_encoder
        self.item_text_encoder_revision = item_text_encoder_revision
        self.item_text_batch_size = item_text_batch_size
        self.item_text_device = item_text_device

    @property
    def text_cache_suffix(self):
        # Changing encoder or revision must never silently reuse other features.
        identity = json.dumps(
            [self.item_text_encoder, self.item_text_encoder_revision, 2]
        ).encode()
        return hashlib.sha256(identity).hexdigest()[:16]

    def _set_item_features(self, data, embeddings, texts, categorical=None):
        data["item"].x = (
            embeddings
            if categorical is None
            else torch.cat([embeddings, categorical], dim=1)
        )
        data["item"].text = list(texts)
        data["item"].text_embedding_dim = embeddings.shape[1]
        data["item"].text_encoder = self.item_text_encoder
        data["item"].text_encoder_revision = self.item_text_encoder_revision or "main"
        gen = torch.Generator().manual_seed(42)
        data["item"].is_train = torch.rand(len(embeddings), generator=gen) > 0.05

    @staticmethod
    def _process_genres(genres, one_hot=True):
        if one_hot:
            return genres

        max_genres = genres.sum(axis=1).max()
        idx_list = []
        for i in range(genres.shape[0]):
            idxs = np.where(genres[i, :] == 1)[0] + 1
            missing = max_genres - len(idxs)
            if missing > 0:
                idxs = np.array(list(idxs) + missing * [0])
            idx_list.append(idxs)
        out = np.stack(idx_list)
        return out

    @staticmethod
    def _remove_low_occurrence(source_df, target_df, index_col):
        if isinstance(index_col, str):
            index_col = [index_col]
        out = target_df.copy()
        for col in index_col:
            count = source_df.groupby(col).agg(ratingCnt=("rating", "count"))
            high_occ = count[count["ratingCnt"] >= 5]
            out = out.merge(high_occ, on=col).drop(columns=["ratingCnt"])
        return out

    def _encode_text_feature(self, text_feat, model=None):
        if model is None:
            model = SentenceTransformer(
                self.item_text_encoder,
                revision=self.item_text_encoder_revision,
                device=self.item_text_device,
            )
        embeddings = model.encode(
            batch_size=self.item_text_batch_size,
            sentences=list(text_feat),
            show_progress_bar=True,
            convert_to_tensor=True,
        ).cpu()
        return embeddings

    @staticmethod
    def _ordered_train_test_split(df, on, train_split=0.8):
        threshold = df.select(pl.quantile(on, train_split)).item()
        return df.with_columns(is_train=pl.col(on) <= threshold)

    @staticmethod
    def _df_to_tensor_dict(df, features):
        out = {}
        for feat in features:
            # Polars may store padded histories as Array and ragged histories
            # as List. Preserve the feature and the batch axis in both cases.
            values = df.get_column(feat).to_list()
            lengths = {len(row) for row in values}
            out[feat] = torch.tensor(values) if len(lengths) <= 1 else values
        fut_out = {
            feat + FUT_SUFFIX: torch.from_numpy(
                df.select(feat + FUT_SUFFIX).to_numpy().copy()
            )
            for feat in features
        }
        out.update(fut_out)
        out["userId"] = torch.from_numpy(df.select("userId").to_numpy().copy())
        return out

    @staticmethod
    def _generate_user_history(
        ratings_df,
        features: List[str] = ["movieId", "rating"],
        window_size: int = 200,
        stride: int = 1,
        train_split: float = 0.8,
    ) -> torch.Tensor:

        if isinstance(ratings_df, pd.DataFrame):
            ratings_df = pl.from_pandas(ratings_df)

        grouped_by_user = (
            ratings_df.sort("userId", "timestamp")
            .group_by_dynamic(
                index_column=pl.int_range(pl.len()),
                every=f"{stride}i",
                period=f"{window_size}i",
                group_by="userId",
            )
            .agg(
                *(pl.col(feat) for feat in features),
                seq_len=pl.col(features[0]).len(),
                max_timestamp=pl.max("timestamp"),
            )
        )

        max_seq_len = grouped_by_user.select(pl.col("seq_len").max()).item()
        split_grouped_by_user = PreprocessingMixin._ordered_train_test_split(
            grouped_by_user, "max_timestamp", train_split
        )
        padded_history = (
            split_grouped_by_user.with_columns(pad_len=max_seq_len - pl.col("seq_len"))
            .filter(pl.col("is_train").or_(pl.col("seq_len") > 1))
            .select(
                pl.col("userId"),
                pl.col("max_timestamp"),
                pl.col("is_train"),
                *(
                    pl.when(pl.col("is_train"))
                    .then(
                        pl.col(feat)
                        .list.concat(
                            pl.lit(-1, dtype=pl.Int64).repeat_by(pl.col("pad_len"))
                        )
                        .list.to_array(max_seq_len)
                    )
                    .otherwise(
                        pl.col(feat)
                        .list.slice(0, pl.col("seq_len") - 1)
                        .list.concat(
                            pl.lit(-1, dtype=pl.Int64).repeat_by(pl.col("pad_len") + 1)
                        )
                        .list.to_array(max_seq_len)
                    )
                    for feat in features
                ),
                *(
                    pl.when(pl.col("is_train"))
                    .then(pl.lit(-1, dtype=pl.Int64))
                    .otherwise(pl.col(feat).list.get(-1))
                    .alias(feat + FUT_SUFFIX)
                    for feat in features
                ),
            )
        )

        out = {}
        out["train"] = PreprocessingMixin._df_to_tensor_dict(
            padded_history.filter(pl.col("is_train")), features
        )
        out["eval"] = PreprocessingMixin._df_to_tensor_dict(
            padded_history.filter(pl.col("is_train").not_()), features
        )

        return out
