"""Export bge-small-en-v1.5 to ONNX with its attention weights as an extra output.

The public ONNX builds only return `last_hidden_state`, so the browser could not show the model's
real attention. This export returns both: the embedding (unchanged, used for retrieval) and
`attentions` = [layers, batch, heads, seq, seq], used by the animated walkthrough.
The model is int8-quantised (dynamic) like the public q8 build, so the download size is the same.

    python export_attention_model.py
"""
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

NAME = "BAAI/bge-small-en-v1.5"
OUT = Path(__file__).resolve().parent.parent / "web" / "public" / "models" / "bge-small-en-v1.5-attn"


class WithAttention(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, output_attentions=True)
        return out.last_hidden_state, torch.stack(out.attentions)


def main() -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModel.from_pretrained(NAME, attn_implementation="eager").eval()
    (OUT / "onnx").mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(OUT)
    model.config.save_pretrained(OUT)

    ex = tok(["a sample sentence for tracing here", "b"], padding=True, return_tensors="pt")
    fp32 = OUT / "onnx" / "model.onnx"
    batch = torch.export.Dim("batch")
    seq = torch.export.Dim("seq", min=2, max=512)
    # the dynamo exporter keeps the attention-mask logic symbolic (the legacy tracer baked in shapes)
    torch.onnx.export(
        WithAttention(model),
        (ex["input_ids"], ex["attention_mask"], ex["token_type_ids"]),
        str(fp32),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state", "attentions"],
        dynamic_shapes=({0: batch, 1: seq}, {0: batch, 1: seq}, {0: batch, 1: seq}),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    q8 = OUT / "onnx" / "model_quantized.onnx"
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True)
    fp32.unlink()

    # sanity check: the quantised CLS embedding matches PyTorch, and attention rows sum to 1
    import onnxruntime as ort

    sess = ort.InferenceSession(str(q8))
    q = tok(["Represent this sentence for searching relevant passages: Neutrophil extracellular traps are released by ANCA-stimulated neutrophils."], return_tensors="np")
    hid, att = sess.run(None, {k: q[k].astype(np.int64) for k in ["input_ids", "attention_mask", "token_type_ids"]})
    with torch.no_grad():
        ref = model(**{k: torch.tensor(v) for k, v in q.items()}).last_hidden_state[0, 0].numpy()
    a, b = hid[0, 0] / np.linalg.norm(hid[0, 0]), ref / np.linalg.norm(ref)
    print(f"cosine(q8 onnx, fp32 torch) = {a @ b:.5f}; attentions {att.shape}, row sums ≈ {att.sum(-1).mean():.4f}")
    print(f"{q8.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
