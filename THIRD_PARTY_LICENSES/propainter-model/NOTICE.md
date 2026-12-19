# ProPainter model

ProPainter ("ProPainter: Improving Propagation and Transformer for Video
Inpainting", Shangchen Zhou, Chongyi Li, Kelvin C.K. Chan and Chen Change
Loy, S-Lab, Nanyang Technological University, ICCV 2023):
https://github.com/sczhou/ProPainter. Its weights, and graphs made from them,
are licensed under the S-Lab License 1.0, in LICENSE next to this file:
**non-commercial use only**. RAFT's weights (Teed and Deng, Princeton,
BSD-3-Clause) are part of ProPainter's release and of `raft.onnx`.

`models/` carries, unchanged, the int8 graphs of Moonbox's ONNX export
https://huggingface.co/moonbox-dev/ProPainter-ONNX (revision
00992f5fe12c03066150f244f86dfaf33ceb45b7, under the same S-Lab License;
weight-only int8): raft, fc_encoder, fc_step_backward, fc_step_forward,
fc_decoder, img_step, gen_encoder, gen_step_backward, gen_step_forward and
gen_transformer (.onnx); their sha256 are in tools/fetch_models.py. The loops
around them (propainter_addon/engine.py) follow that export's pipeline.py.
