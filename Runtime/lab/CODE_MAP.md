# CODE MAP

## config.py

## model.py
| def MBConvNorm | model.py:22 | |
| def _conv_output_shape | model.py:27 | |
| def _relative_position_index | model.py:34 | |
| def _ratio | model.py:45 | |
| class ConvBlock | model.py:49 | |
| class SqueezeExciteBlock | model.py:61 | |
| class MBConv | model.py:76 | |
| class RelativePositionalMultiHeadAttention | model.py:119 | |
| class SwapAxes | model.py:166 | |
| class WindowPartition | model.py:175 | |
| class WindowDepartition | model.py:184 | |
| class PartitionAttentionLayer | model.py:193 | |
| class MaxVitLayer | model.py:246 | |
| class MaxVitBlock | model.py:269 | |
| class MaxVit | model.py:288 | |

## engine.py
| def build_optimizer | engine.py:14 | |
| def build_mixup | engine.py:41 | |
| def loss_fn | engine.py:53 | |

## data.py
| def to_input | data.py:8 | |
| def _factor | data.py:13 | |
| def _gray | data.py:17 | |
| def augment | data.py:21 | |
