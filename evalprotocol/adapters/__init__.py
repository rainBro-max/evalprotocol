"""Domain adapters: connect the generic protocol to a concrete evaluation backend."""

from .wsn import protocol_config_from_yaml, wsn_instance_factory, wsn_score, matlab_batch_scores

__all__ = ["protocol_config_from_yaml", "wsn_instance_factory", "wsn_score",
           "matlab_batch_scores"]
