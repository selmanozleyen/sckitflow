"""Tests for :class:`NeuralVelocity` built from :class:`NeuralVelocityConfig`."""

import pandas as pd
import pytest
import torch

from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.data._dims import DataDimensions


def _dims(**kwargs) -> DataDimensions:
    fields = dict.fromkeys(
        (
            "condition_reps_dims",
            "condition_continuous_dims",
            "response_reps_dims",
            "response_continuous_dims",
            "groups_reps_dims",
            "source_lin_dim",
            "source_quad_dim",
            "target_lin_dim",
            "target_quad_dim",
        )
    )
    return DataDimensions(state_dim=5, feature_names=pd.Index(list("abcde")), **{**fields, **kwargs})


def test_default_field_sees_the_scale_and_offset_of_the_state():
    torch.manual_seed(0)
    module = NeuralVelocityConfig().build(_dims())
    t, x = torch.rand(8), torch.randn(8, 5)
    assert not torch.allclose(module(t, x), module(t, 3 * x + 7))


def test_sources_sharing_the_state_are_encoded_from_it():
    """``source_state_dim=None`` means the sources share the targets' state, so the encoder reads ``state_dim``."""
    torch.manual_seed(0)
    cfg = NeuralVelocityConfig(source_encoder=MLPEncoderConfig(mlp=MLPConfig(), output_dim=4))
    module = cfg.build(_dims())
    t, x = torch.rand(8), torch.randn(8, 5)
    assert not torch.allclose(module(t, x, source=torch.randn(8, 5)), module(t, x, source=torch.randn(8, 5)))


def test_encode_condition_is_the_condition_encoder_alone():
    """The source encoder, which ``_encode_condition`` folds in, plays no part."""
    torch.manual_seed(0)
    encoder = SetEncoderConfig(
        output_dim=6, categorical_input_layers={"drug": MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)}
    )
    source_encoder = MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)
    dims = _dims(condition_reps_dims={"drug": 3})
    module = NeuralVelocityConfig(condition_encoder=encoder, source_encoder=source_encoder).build(dims).eval()
    cond = {"drug": torch.randn(2, 1, 3)}

    z = module.encode_condition(cond)
    assert z.shape == (2, 6)
    torch.testing.assert_close(z, module._field["condition_encoder"](cond))
    assert NeuralVelocityConfig().build(_dims()).encode_condition(cond) is None


def _conditioned(p: float) -> NeuralVelocityConfig:
    encoder = SetEncoderConfig(
        output_dim=16,
        categorical_input_layers={"drug": MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)},
    )
    return NeuralVelocityConfig(condition_encoder=encoder, condition_dropout_p=p)


def test_condition_dropout_acts_in_training_only_and_adds_no_weights():
    torch.manual_seed(0)
    dims = _dims(condition_reps_dims={"drug": 3})
    dropped, plain = _conditioned(0.5).build(dims), _conditioned(0.0).build(dims)
    plain.load_state_dict(dropped.state_dict())  # a model saved either way loads into the other
    t, x, cond = torch.rand(8), torch.randn(8, 5), {"drug": torch.randn(1, 2, 3)}
    assert not torch.allclose(dropped(t, x, condition_dict=cond), dropped(t, x, condition_dict=cond))
    dropped.eval()
    torch.testing.assert_close(dropped(t, x, condition_dict=cond), plain.eval()(t, x, condition_dict=cond))


def test_condition_dropout_needs_a_condition_encoder():
    with pytest.raises(ValueError, match="condition_encoder"):
        NeuralVelocityConfig(condition_dropout_p=0.5)
