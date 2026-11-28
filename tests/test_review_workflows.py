import gzip
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import gin
import pytest
import torch

from data.amazon import parse
from data.downloads import verify_p5_archive
from data.processed import ItemData, RecDataset, validate_features

# This is a source-tree verification script, not an installed Python package.
# Load it explicitly so the pytest console command works like python -m pytest.
prepare_fixture = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "review_smoke.py")
)["prepare_fixture"]


@pytest.fixture
def small_encoder(monkeypatch):
    calls = []

    class Encoder:
        def __init__(self, name, revision=None, device=None):
            calls.append((name, revision, device))

        def encode(self, sentences, batch_size, **kwargs):
            calls.append(batch_size)
            # Offline tests use a deterministic encoder stub; the manual smoke
            # command separately verifies real, pinned Hugging Face weights.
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


def test_memory_profiler_records_training_failure(tmp_path):
    config = tmp_path / "unsupported.gin"
    config.write_text("import data.processed\ntrain.dataset=%data.processed.RecDataset.ML_1M\n")
    output = tmp_path / "memory.json"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/profile_memory.py"),
         "--output", str(output), "train_decoder", str(config)],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "supports Amazon Reviews only" in result.stderr
    report = json.loads(output.read_text())
    assert report["result"] == "failed"
    assert report["peaks"]["rss_bytes"] > 0
