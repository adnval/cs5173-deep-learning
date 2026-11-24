"""Tests for ChuKevin_HW4Notebook.ipynb.

The notebook stays self-contained for Kaggle, so these tests execute only the cells tagged
"lib" (config, data loading, parsing, splits, pre-processing, models, training, test_model) and
check them through the names those cells define. Run from homework/hw4:
    .venv/Scripts/python -m pytest tests -q
"""
import os
import pathlib

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch

HW4 = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = HW4 / "ChuKevin_HW4Notebook.ipynb"


@pytest.fixture(scope="session")
def nb():
    os.environ["HW4_DATA_DIR"] = str(HW4 / "assignment")
    cells = nbformat.read(NOTEBOOK, as_version=4).cells
    ns = {"__name__": "hw4_notebook"}
    for cell in cells:
        if cell.cell_type == "code" and "lib" in cell.metadata.get("tags", []):
            exec(compile(cell.source, "<notebook>", "exec"), ns)
    return ns


def test_every_graph_is_parsed_with_21_node_inputs(nb):
    assert len(nb["train_graphs"]) == 480 and len(nb["test_graphs"]) == 120
    g = nb["train_graphs"][0]
    assert g.num_nodes == 44
    assert g.x.shape == (44, 21)  # 18 node attributes + one-hot of 3 node types
    assert torch.equal(g.x[:, 18:].sum(1), torch.ones(44))  # one-hot rows
    assert g.edge_index.shape[0] == 2 and int(g.edge_index.max()) < 44


def test_enzyme_class_is_shifted_to_0_based(nb):
    labels = sorted({int(g.y) for g in nb["train_graphs"]})
    assert labels == [0, 1, 2, 3, 4, 5]
    assert not hasattr(nb["test_graphs"][0], "y") or nb["test_graphs"][0].y is None


def test_split_is_stratified_70_15_15(nb):
    tr, va, te = nb["train_idx"], nb["val_idx"], nb["test_idx"]
    assert (len(tr), len(va), len(te)) == (336, 72, 72)
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)
    y = np.array([int(g.y) for g in nb["train_graphs"]])
    assert np.bincount(y[va], minlength=6).tolist() == [12] * 6
    assert np.bincount(y[te], minlength=6).tolist() == [12] * 6


def test_normalization_stats_come_from_training_split_only(nb):
    raw = torch.cat([nb["train_graphs"][i].x_raw for i in nb["train_idx"]])
    assert torch.allclose(nb["ATTR_MEAN"], raw.mean(0), atol=1e-5)
    # the standardized training attributes have mean ~0
    scaled = torch.cat([nb["train_set"][i].x[:, :18] for i in range(len(nb["train_set"]))])
    assert scaled.mean(0).abs().max() < 1e-4


def test_each_model_maps_a_batch_of_graphs_to_6_logits(nb):
    from torch_geometric.loader import DataLoader
    batch = next(iter(DataLoader(nb["train_set"], batch_size=8)))
    assert list(nb["MODEL_BUILDERS"]) == ["GCN-1 layer", "GCN-2 layer", "GAT"]
    for builder in nb["MODEL_BUILDERS"].values():
        model = builder().eval()
        assert model(batch.x, batch.edge_index, batch.batch).shape == (8, 6)


def test_train_model_keeps_best_validation_checkpoint_and_scores_held_out_split(nb, tmp_path):
    r = nb["train_model"]("GCN-1 layer", lr=0.01, seed=0, num_epochs=3, log_dir=str(tmp_path))
    assert len(r["history"]["val_f1"]) == 3
    assert r["best_val_f1"] == pytest.approx(max(r["history"]["val_f1"]))
    for k in ("test_f1", "test_acc", "test_auc"):
        assert 0.0 <= r[k] <= 1.0
    assert r["test_probs"].shape == (72, 6)
    assert list(tmp_path.glob("*.png"))  # training/testing log screenshot


def test_test_model_writes_submission_in_sample_order(nb, tmp_path):
    r = nb["train_model"]("GCN-2 layer", lr=0.01, seed=0, num_epochs=2, log_dir=str(tmp_path))
    weights = tmp_path / "w.pt"
    nb["save_best_weights"](r, str(weights))
    out = tmp_path / "submission.csv"
    nb["test_model"](str(weights), out_csv=str(out))
    sub = pd.read_csv(out)
    sample = pd.read_csv(HW4 / "assignment" / "sample_submission.csv")
    assert list(sub.columns) == ["graph_id", "label"]
    assert sub["graph_id"].tolist() == sample["graph_id"].tolist()
    assert sub["label"].between(1, 6).all()


def test_test_model_on_held_out_split_matches_training_scores(nb, tmp_path):
    r = nb["train_model"]("GAT", lr=0.01, seed=0, num_epochs=2, log_dir=str(tmp_path))
    weights = tmp_path / "w.pt"
    nb["save_best_weights"](r, str(weights))
    scores = nb["test_model"](str(weights), held_out=True)
    assert scores["f1"] == pytest.approx(r["test_f1"], abs=1e-6)
