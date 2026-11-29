import gin
import random
import torch

from data.amazon import AmazonReviews
from data.ml1m import RawMovieLens1M
from data.ml32m import RawMovieLens32M
from data.schemas import SeqBatch
from enum import Enum
from torch import Tensor
from torch.utils.data import Dataset

PROCESSED_MOVIE_LENS_SUFFIX = "/processed/data.pt"


@gin.constants_from_enum
class RecDataset(Enum):
    AMAZON = 1
    ML_1M = 2
    ML_32M = 3


DATASET_NAME_TO_RAW_DATASET = {
    RecDataset.AMAZON: AmazonReviews,
    RecDataset.ML_1M: RawMovieLens1M,
    RecDataset.ML_32M: RawMovieLens32M,
}


DATASET_NAME_TO_MAX_SEQ_LEN = {
    RecDataset.AMAZON: 20,
    RecDataset.ML_1M: 200,
    RecDataset.ML_32M: 200,
}


def validate_features(dataset, input_dim, checkpoint_path=None):
    """Reject dimension mismatches and reuse of a different encoder's checkpoint."""
    if dataset.feature_dim != input_dim:
        raise ValueError(
            f"Encoder produces {dataset.feature_dim} features, but vae_input_dim="
            f"{input_dim}. Set vae_input_dim to the encoder's output width."
        )
    if checkpoint_path is None:
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    previous = checkpoint.get("preprocessing")
    if previous is None:
        if (
            dataset.preprocessing["encoder"] != "sentence-transformers/sentence-t5-xxl"
            or dataset.preprocessing["revision"] is not None
        ):
            raise ValueError(
                "This legacy checkpoint has no encoder metadata. Use the original "
                "sentence-t5-xxl encoder or train a new tokenizer checkpoint."
            )
    elif previous != dataset.preprocessing:
        raise ValueError(
            "Checkpoint preprocessing does not match this dataset's text encoder "
            "and revision. Use matching features or train a new tokenizer."
        )


class ItemData(Dataset):
    def __init__(
        self,
        root: str,
        *args,
        force_process: bool = False,
        dataset: RecDataset = RecDataset.ML_1M,
        train_test_split: str = "all",
        **kwargs,
    ) -> None:

        raw_dataset_class = DATASET_NAME_TO_RAW_DATASET[dataset]
        raw_data = raw_dataset_class(
            root=root, *args, force_reload=force_process, **kwargs
        )
        graph = raw_data.get(0)

        if train_test_split == "train":
            filt = graph["item"]["is_train"]
        elif train_test_split == "eval":
            filt = ~graph["item"]["is_train"]
        elif train_test_split == "all":
            filt = torch.ones_like(graph["item"]["x"][:, 0], dtype=bool)
        else:
            raise ValueError("train_test_split must be 'train', 'eval', or 'all'.")

        self.item_data, self.item_text = (
            graph["item"]["x"][filt],
            [
                text for text, keep in zip(graph["item"]["text"], filt.tolist())
                if keep
            ],
        )
        self.feature_dim = graph["item"].text_embedding_dim
        self.preprocessing = {
            "encoder": raw_data.item_text_encoder,
            "revision": raw_data.item_text_encoder_revision,
            "feature_dim": self.feature_dim,
        }

    def __len__(self):
        return self.item_data.shape[0]

    def __getitem__(self, idx):
        item_ids = (
            torch.tensor(idx).unsqueeze(0) if not isinstance(idx, torch.Tensor) else idx
        )
        x = self.item_data[idx, : self.feature_dim]
        return SeqBatch(
            user_ids=-1 * torch.ones_like(item_ids.squeeze(0)),
            ids=item_ids,
            ids_fut=-1 * torch.ones_like(item_ids.squeeze(0)),
            x=x,
            x_fut=-1 * torch.ones_like(item_ids.squeeze(0)),
            seq_mask=torch.ones_like(item_ids, dtype=bool),
        )


class SeqData(Dataset):
    def __init__(
        self,
        root: str,
        *args,
        is_train: bool = True,
        subsample: bool = False,
        force_process: bool = False,
        dataset: RecDataset = RecDataset.ML_1M,
        **kwargs,
    ) -> None:

        assert (not subsample) or is_train, "Can only subsample on training split."

        raw_dataset_class = DATASET_NAME_TO_RAW_DATASET[dataset]
        max_seq_len = DATASET_NAME_TO_MAX_SEQ_LEN[dataset]

        raw_data = raw_dataset_class(
            root=root, *args, force_reload=force_process, **kwargs
        )
        graph = raw_data.get(0)

        split = "train" if is_train else "test"
        self.subsample = subsample
        self.sequence_data = graph[("user", "rated", "item")]["history"][split]

        if not self.subsample:
            self.sequence_data["itemId"] = torch.nn.utils.rnn.pad_sequence(
                [
                    torch.as_tensor(l[-max_seq_len:]).clone()
                    for l in self.sequence_data["itemId"]
                ],
                batch_first=True,
                padding_value=-1,
            )

        self._max_seq_len = max_seq_len
        self.item_data = graph["item"]["x"]
        self.feature_dim = graph["item"].text_embedding_dim
        self.split = split

    @property
    def max_seq_len(self):
        return self._max_seq_len

    def __len__(self):
        return self.sequence_data["userId"].shape[0]

    def __getitem__(self, idx):
        user_ids = self.sequence_data["userId"][idx]

        if self.subsample:
            history = self.sequence_data["itemId"][idx]
            future = self.sequence_data["itemId_fut"][idx]
            history = (
                history.reshape(-1).tolist()
                if isinstance(history, Tensor)
                else list(history)
            )
            future = (
                future.reshape(-1).tolist()
                if isinstance(future, Tensor)
                else list(future)
                if isinstance(future, (list, tuple))
                else [future]
            )
            if future and isinstance(future[0], list):
                future = [item for values in future for item in values]

            # Processed datasets may store histories as Python lists or padded
            # tensors.  Normalize both representations and never sample the
            # -1 padding sentinel as a training target.
            seq = [int(item) for item in history + future if int(item) >= 0]
            if len(seq) < 3:
                raise ValueError(
                    "A subsampled training sequence needs at least three valid items."
                )
            start_idx = random.randint(0, max(0, len(seq) - 3))
            end_idx = random.randint(
                start_idx + 3, min(len(seq), start_idx + self.max_seq_len + 1)
            )
            sample = seq[start_idx:end_idx]

            item_ids = torch.tensor(
                sample[:-1] + [-1] * (self.max_seq_len - len(sample[:-1]))
            )
            item_ids_fut = torch.tensor([sample[-1]])

        else:
            item_ids = self.sequence_data["itemId"][idx]
            item_ids_fut = self.sequence_data["itemId_fut"][idx]

        assert (item_ids >= -1).all(), "Invalid movie id found"
        feature_dim = getattr(self, "feature_dim", 768)
        x = self.item_data[item_ids, :feature_dim]
        x[item_ids == -1] = -1

        x_fut = self.item_data[item_ids_fut, :feature_dim]
        x_fut[item_ids_fut == -1] = -1

        return SeqBatch(
            user_ids=user_ids,
            ids=item_ids,
            ids_fut=item_ids_fut,
            x=x,
            x_fut=x_fut,
            seq_mask=(item_ids >= 0),
        )
