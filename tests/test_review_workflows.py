import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import gin
import pytest
import torch

from data.amazon import parse
from data.downloads import verify_p5_archive
from data.processed import ItemData, RecDataset, validate_features


def prepare_fixture(root):
    """Write 32 fictional catalog items and 12 short user sequences."""
    root = Path(root) / "raw" / "beauty"
    root.mkdir(parents=True, exist_ok=True)
    mapping = {f"fixture-{i}": i + 1 for i in range(32)}
    (root / "datamaps.json").write_text(json.dumps({"item2id": mapping}))
    with gzip.open(root / "meta.json.gz", "wt", encoding="utf-8") as stream:
        for i, asin in enumerate(mapping):
            stream.write(repr({
                "asin": asin,
                "title": f"Example {['soap', 'shampoo', 'cream', 'brush'][i % 4]} {i}",
                "brand": f"Fictional brand {i % 3}",
                "categories": [["Beauty", "Synthetic example"]],
                "price": f"{i + 1}.00",
            }) + "\n")
    sequences = [
        " ".join(map(str, [u + 1] + [(u * 2 + j) % 32 + 1 for j in range(8)]))
        for u in range(12)
    ]
    (root / "sequential_data.txt").write_text("\n".join(sequences) + "\n")


@pytest.fixture
def small_encoder(monkeypatch):
    calls = []

    class Encoder:
        def __init__(self, name, revision=None, device=None):
            calls.append((name, revision, device))

        def encode(self, sentences, batch_size, **kwargs):
            calls.append(batch_size)
            # Offline tests use a deterministic encoder stub.
            return torch.arange(len(sentences) * 6).reshape(-1, 6).float() / 100

    monkeypatch.setattr("data.preprocessing.SentenceTransformer", Encoder)
    return calls


def test_encoder_cache_separation_and_force_reprocessing(tmp_path, small_encoder):
    prepare_fixture(tmp_path)
    kwargs = dict(root=str(tmp_path), split="beauty", dataset=RecDataset.AMAZON,
                  item_text_encoder="small", item_text_encoder_revision="r1",
                  item_text_batch_size=7, item_text_device="cpu")
    items = ItemData(**kwargs)
    assert items[torch.arange(2)].x.shape == (2, 6)
    assert small_encoder == [("small", "r1", "cpu"), 7]
    ItemData(**kwargs)
    assert len(small_encoder) == 2  # Cached load must not instantiate an encoder.
    ItemData(**dict(kwargs, item_text_encoder_revision="r2"))
    assert len(list((tmp_path / "processed").glob("data_beauty_*.pt"))) == 2
    ItemData(**dict(kwargs, force_process=True))
    assert len(small_encoder) == 6


def test_checkpoint_rejects_same_width_different_encoder(tmp_path):
    dataset = SimpleNamespace(feature_dim=6, preprocessing={"encoder": "new", "revision": "r1", "feature_dim": 6})
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"preprocessing": dict(dataset.preprocessing, encoder="old")}, checkpoint)
    with pytest.raises(ValueError, match="does not match"):
        validate_features(dataset, 6, checkpoint)
    with pytest.raises(ValueError, match="vae_input_dim"):
        validate_features(dataset, 8)
    torch.save({}, checkpoint)
    with pytest.raises(ValueError, match="legacy checkpoint"):
        validate_features(dataset, 6, checkpoint)


def test_archive_rejects_html_and_checksum_mismatch(tmp_path, monkeypatch):
    archive = tmp_path / "archive.zip"
    archive.write_text("<html>Quota exceeded</html>")
    with pytest.raises(RuntimeError, match="quota or sign-in"):
        verify_p5_archive(archive)
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("data/beauty/example.txt", "fixture")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_p5_archive(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr("data.downloads.P5_SHA256", digest)
    assert verify_p5_archive(archive) == digest


def test_archive_rejects_traversal(tmp_path, monkeypatch):
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escape.txt", "fixture")
    monkeypatch.setattr("data.downloads.P5_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(RuntimeError, match="unsafe member"):
        verify_p5_archive(archive)


def test_metadata_parser_rejects_expressions(tmp_path):
    metadata = tmp_path / "meta.gz"
    with gzip.open(metadata, "wt") as stream:
        stream.write("dict(asin='not-a-literal')\n")
    with pytest.raises(ValueError):
        list(parse(metadata))


@pytest.mark.parametrize("dataset", [RecDataset.ML_1M, RecDataset.ML_32M])
def test_movielens_tokenizer_features(tmp_path, small_encoder, dataset):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "movies.dat").write_text("".join(f"{i}::Film {i} (2000)::Drama|Comedy\n" for i in range(1, 11)))
    (raw / "users.dat").write_text("".join(f"{i}::M::25::1::00000\n" for i in range(1, 9)))
    (raw / "ratings.dat").write_text("".join(f"{u}::{i}::4::{u * 100 + i}\n" for u in range(1, 9) for i in range(1, 11)))
    (raw / "movies.csv").write_text("movieId,title,genres\n" + "".join(f"{i},Film {i} (2000),Drama|Comedy\n" for i in range(1, 11)))
    (raw / "ratings.csv").write_text("userId,movieId,rating,timestamp\n" + "".join(f"{u},{i},4,{u * 100 + i}\n" for u in range(1, 9) for i in range(1, 11)))
    (raw / "links.csv").write_text("movieId,imdbId,tmdbId\n")
    (raw / "tags.csv").write_text("userId,movieId,tag,timestamp\n")
    items = ItemData(root=str(tmp_path), dataset=dataset,
                     item_text_encoder="small", train_test_split="train")
    assert len(items) > 0
    assert items[torch.arange(2)].x.shape == (2, 6)  # Excludes appended genres.
    assert len(items.item_text) == len(items)


def test_decoder_eval_loss_weights_uneven_batches(tmp_path, small_encoder, monkeypatch):
    import train_decoder

    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    prepare_fixture(tmp_path / "dataset")
    logs = []
    monkeypatch.setattr(train_decoder, "wandb", SimpleNamespace(
        login=lambda: None, init=lambda **kwargs: None, log=logs.append, finish=lambda: None,
    ))

    model = train_decoder.EncoderDecoderRetrievalModel
    forward = model.forward

    def known_eval_loss(self, batch):
        if self.training:
            return forward(self, batch)
        loss = {8: 1.0, 4: 4.0}[len(batch.user_ids)]
        return SimpleNamespace(loss=torch.tensor(loss))

    monkeypatch.setattr(model, "forward", known_eval_loss)
    train_decoder.train(
        dataset=RecDataset.AMAZON, dataset_folder=str(tmp_path / "dataset"),
        save_dir_root=str(tmp_path / "decoder") + "/", dataset_split="beauty",
        item_text_encoder="small", item_text_device="cpu", vae_input_dim=6,
        vae_hidden_dims=[8], vae_embed_dim=4, vae_codebook_size=4, vae_n_layers=2,
        vae_n_cat_feats=0, t5_d_model=8, t5_num_heads=2, t5_d_ff=16, t5_num_layers=1,
        batch_size=8, iterations=1, partial_eval_every=1, wandb_logging=True, seed=13,
    )

    # The 12 users form batches of 8 and 4, with mean losses of 1 and 4.
    assert [log["eval_loss"] for log in logs if "eval_loss" in log] == pytest.approx([2.0])


def test_both_training_stages_save_and_reload(tmp_path, small_encoder, monkeypatch):
    import train_decoder
    import train_rqvae

    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    prepare_fixture(tmp_path / "dataset")
    common = dict(dataset=RecDataset.AMAZON, dataset_folder=str(tmp_path / "dataset"),
                  item_text_encoder="small", item_text_device="cpu", vae_input_dim=6,
                  vae_hidden_dims=[8], vae_embed_dim=4, vae_codebook_size=4,
                  vae_n_layers=2, vae_n_cat_feats=0, batch_size=4, iterations=1, seed=13)
    train_rqvae.train(**common, save_dir_root=str(tmp_path / "rqvae") + "/",
                      eval_every=1, save_model_every=1)
    checkpoint = tmp_path / "rqvae/checkpoint_0.pt"
    assert torch.load(checkpoint, weights_only=False)["preprocessing"]["encoder"] == "small"
    assert not (tmp_path / "rqvae/checkpoint_1.pt").exists()
    train_rqvae.train(**common, pretrained_rqvae_path=str(checkpoint),
                      save_dir_root=str(tmp_path / "rqvae") + "/",
                      eval_every=1, save_model_every=1)
    assert torch.load(tmp_path / "rqvae/checkpoint_1.pt", weights_only=False)["iter"] == 1
    train_decoder.train(**common, pretrained_rqvae_path=str(checkpoint),
                        save_dir_root=str(tmp_path / "decoder") + "/",
                        t5_d_model=8, t5_num_heads=2, t5_d_ff=16, t5_num_layers=1,
                        partial_eval_every=1, full_eval_every=1, top_k_for_generation=2,
                        top_k_eval_list=[1, 2])
    assert (tmp_path / "decoder/checkpoint_0.pt").is_file()
    train_decoder.train(**common, pretrained_rqvae_path=str(checkpoint),
                        pretrained_decoder_path=str(tmp_path / "decoder/checkpoint_0.pt"),
                        save_dir_root=str(tmp_path / "decoder") + "/",
                        t5_d_model=8, t5_num_heads=2, t5_d_ff=16, t5_num_layers=1,
                        partial_eval_every=1, full_eval_every=1, top_k_for_generation=2,
                        top_k_eval_list=[1, 2])
    assert torch.load(tmp_path / "decoder/checkpoint_1.pt", weights_only=False)["iter"] == 1
    # The retriever reused preprocessing rather than re-encoding the catalog.
    assert len(small_encoder) == 2


@pytest.mark.parametrize("config", sorted(Path("configs").glob("*.gin")), ids=lambda p: p.name)
def test_shipped_configs_parse(config):
    gin.clear_config()
    try:
        with gin.config_scope(config.stem):
            if config.name.startswith("decoder"):
                import train_decoder
            else:
                import train_rqvae
            # Each script's unqualified 'train' is intentionally ambiguous if
            # both are imported; use the actual selector for this parse check.
            module = "train_decoder" if config.name.startswith("decoder") else "train_rqvae"
            text = config.read_text().replace("train.", f"{module}.train.")
            gin.parse_config(text)
    finally:
        gin.clear_config()
