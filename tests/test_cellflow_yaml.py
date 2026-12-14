"""The CellFlow YAML under ``docs/configs`` trains, saves and predicts with nothing but the file and the data."""

from pathlib import Path

import lightning as pl
import numpy as np
import pytest
import scipy.sparse as sp
import torch
import yaml
from anndata import AnnData
from tests.data.shared import with_split

from sckitflow import Model, ModelConfig
from sckitflow.core.methods import MatchedTrainingMethod
from sckitflow.data import FlowDataModule
from sckitflow.dataset.sim import get_dummy_adata
from sckitflow.training import TrainingPlan, predict_adata

CELLFLOW = Path(__file__).parents[1] / "docs" / "configs" / "cellflow.yaml"


@pytest.fixture(scope="module")
def adata() -> AnnData:
    rng = np.random.default_rng(0)
    adata = get_dummy_adata(
        n_obs_pert=600,
        n_obs_ctrl=200,
        n_genes=10,
        obsm_keys_to_dim={"X_pca": 8},
        obs_columns_to_nunique_and_prefix={"drug1": (3, "drug"), "drug2": (3, "drug"), "cell_line": (2, "cell_line")},
        uns_keys_to_nunique_prefix_and_dim={"drug": (3, "drug", 16), "cell_line": (2, "cell_line", 4)},
        obs_columns_to_fixed_val={"drug1": "control", "drug2": "control"},
        rng=rng,
    )
    adata.X = sp.csr_matrix(adata.X)  # real counts are sparse; OT must not read them
    adata.obsm["X_pca"] = rng.standard_normal((adata.n_obs, 8))  # the dummy obsm is all zeros, which OT cannot scale
    # the experiment's split, written before the data reaches the run (`split_by: split` in the YAML)
    return with_split(
        adata, cols=("cell_line", "drug1", "drug2"), labels=("train",) * 4 + ("test",), control_col="drug1"
    )


def _spec() -> ModelConfig:
    return ModelConfig.from_spec(yaml.safe_load(CELLFLOW.read_text()))


def test_cellflow_yaml_trains_saves_and_predicts(tmp_path, adata: AnnData):
    model = _spec().build(adata)
    # the experiment's side, set by a pipeline: a smaller run of the same model
    datamodule = FlowDataModule(model.manager, model.dims, adata, batch_size=32, n_train_steps=3)
    plan = TrainingPlan(
        model.training_method, torch.optim.Adam(model.module.parameters(), lr=1e-4), val_names=datamodule.val_names
    )
    assert isinstance(plan.training_method, MatchedTrainingMethod)
    before = {k: v.clone() for k, v in plan.module.state_dict().items()}
    matcher, calls = plan.training_method.matcher, []
    match_fn = matcher.match_fn
    matcher._match_fn = lambda **kw: calls.append(1) or match_fn(**kw)

    pl.Trainer(max_steps=3, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False).fit(
        plan, datamodule=datamodule
    )
    assert len(calls) == 3  # every step is OT-matched
    assert any(not v.equal(before[k]) for k, v in plan.module.state_dict().items())

    model.save_pretrained(tmp_path)
    loaded = Model.from_pretrained(tmp_path, adata)
    for k, v in model.module.state_dict().items():
        assert loaded.module.state_dict()[k].equal(v)

    pred = predict_adata(
        loaded.manager, loaded.dims, loaded.inference_method, adata[~adata.obs["is_control"]].copy(), max_per_group=8
    )
    assert isinstance(pred, AnnData)
    assert pred.n_obs > 0
    assert torch.isfinite(torch.as_tensor(np.asarray(pred.X))).all()


def test_input_dim_comes_from_the_data():
    module = yaml.safe_load(CELLFLOW.read_text())["module"]
    module["condition_encoder"]["categorical_input_layers"]["drug"]["input_dim"] = 3
    with pytest.raises(ValueError, match="input_dim"):
        ModelConfig.from_spec({**yaml.safe_load(CELLFLOW.read_text()), "module": module})


def test_match_only_group_matches_controls_without_entering_the_condition(adata: AnnData):
    """A cell line that only picks the controls: no representation, no condition input, still a group."""
    spec = yaml.safe_load(CELLFLOW.read_text())
    del spec["data"]["groups_reps"]
    spec["data"]["match_only_groups"] = ["cell_line"]
    del spec["module"]["condition_encoder"]["categorical_input_layers"]["cell_line"]
    model = ModelConfig.from_spec(spec).build(adata)
    assert model.dims.groups_reps_dims == {}
    assert model.manager.group_cols[0] == "cell_line"
    datamodule = FlowDataModule(model.manager, model.dims, adata, batch_size=32, n_train_steps=2)
    plan = TrainingPlan(model.training_method, torch.optim.Adam(model.module.parameters()))
    pl.Trainer(max_steps=2, accelerator="cpu", logger=False, enable_checkpointing=False, enable_progress_bar=False).fit(
        plan, datamodule=datamodule
    )
    perturbed = adata[~adata.obs["is_control"]].copy()
    pred = predict_adata(model.manager, model.dims, model.inference_method, perturbed, max_per_group=4)
    assert set(pred.obs["cell_line"]) == set(perturbed.obs["cell_line"])

    tagged = adata.copy()  # each cell's cell line in its first state feature, so a source says where it came from
    ids = {line: i for i, line in enumerate(sorted(tagged.obs["cell_line"].unique()))}
    tagged.obsm["X_pca"][:, 0] = tagged.obs["cell_line"].map(ids).to_numpy(dtype=float)
    for step_data, leaf in model.manager.get_eval_loader(tagged):
        assert set(step_data["source_state"][:, 0].round().tolist()) == {ids[leaf[0]]}


def test_match_only_group_must_be_a_group():
    spec = yaml.safe_load(CELLFLOW.read_text())
    spec["data"]["match_only_groups"] = ["tissue"]
    with pytest.raises(ValueError, match="tissue"):
        ModelConfig.from_spec(spec).data.build()


def test_only_the_encoded_groups_enter_the_condition(adata: AnnData):
    """With an encoded and a match-only group, only the encoded one has a representation and an input."""
    adata = adata.copy()
    adata.obs["batch"] = np.where(np.arange(adata.n_obs) % 2, "b0", "b1")
    spec = yaml.safe_load(CELLFLOW.read_text())
    spec["data"]["groups"] = ["cell_line", "batch"]
    spec["data"]["match_only_groups"] = ["batch"]
    model = ModelConfig.from_spec(spec).build(adata)
    assert model.dims.groups_reps_dims == {"cell_line": 4}
    step_data, leaf = next(iter(model.manager.get_eval_loader(adata)))
    assert leaf[:2] in {tuple(row) for row in adata.obs[["cell_line", "batch"]].to_numpy()}
    assert "cell_line" in step_data["target_group_data"]
    assert "batch" not in step_data["target_group_data"]
