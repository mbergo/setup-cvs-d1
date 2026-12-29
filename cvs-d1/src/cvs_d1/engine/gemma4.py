"""Gemma 4 as the base model: the same prompt, token layout and yes/no readout as cvs_d1.engine.qwen35, on Gemma 4.

Gemma4Scorer has Qwen35Scorer's interface (entry, root, readout, tokens, meta), so training (cvs_d1.training.finetune) and
serving (cvs_d1.engine.tree.TreeServer) use it unchanged. What differs is the forward pass: cvs_d1.engine.tree.score is
written by hand for Qwen3.5's layers, so here score_trees runs each leaf as its own sequence (root + question + leaf,
cvs_d1.engine.tree.leaf_paths) through the model's own forward. Scores are exact by construction; the text is encoded
once per candidate, not once per request (ponytail: a tree forward for Gemma needs its sliding-window layers handled).

Bases: BASES names the two tried here; any Hugging Face id of a Gemma 4 checkpoint works. Text only for now: an image
part is refused (ponytail: Gemma's own vision tower, as qwen35.Qwen35Scorer.visual does for Qwen).
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..core.schemas import InputTooLong, ValidationError, is_image
from .qwen35 import INSTRUCTION, place_model
from .tree import leaf_paths

BASES = {"gemma-4-e4b": "google/gemma-4-E4B-it", "gemma-4-12b": "google/gemma-4-12B-it", "gemma-4-26b-a4b": "google/gemma-4-26B-A4B"}
DEFAULT_BASE = "gemma-4-e4b"


def base_of(adapter) -> str | None:
    """The base model an adapter directory was trained on (PEFT's adapter_config.json), or None."""
    cfg = Path(adapter) / "adapter_config.json" if adapter else None
    return json.loads(cfg.read_text()).get("base_model_name_or_path") if cfg and cfg.exists() else None


def is_gemma(base) -> bool:
    return bool(base) and "gemma" in base.lower()


class Gemma4Scorer:
    def __init__(self, adapter=None, base=None, device="cuda", dtype="bfloat16", max_length=32768, max_batch_tokens=16384, quantize=None):
        from transformers import AutoModelForCausalLM

        self.device, self.dtype, self.max_length, self.max_batch_tokens = device, dtype, max_length, max_batch_tokens
        model_id = BASES.get(base or "", base) or base_of(adapter) or BASES[DEFAULT_BASE]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if quantize:  # bitsandbytes weights while loading; the adapter stays a LoRA on top (not merged)
            from transformers import BitsAndBytesConfig

            if quantize not in ("8bit", "4bit"):
                raise ValueError(f"quantize must be 8bit or 4bit, not {quantize!r}")
            q = (
                BitsAndBytesConfig(load_in_8bit=True)
                if quantize == "8bit"
                else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=q, device_map={"": device}, dtype=torch.bfloat16
            )
            self.model.eval()
        else:
            self.model = place_model(AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)), device, dtype)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.pad = self.tokenizer.pad_token_id
        self.answer_ids = []
        for s in ["yes", "no"]:
            ids = self.tokens(s)
            if len(ids) != 1:
                raise ValueError(f"{model_id}: {s} needs {len(ids)} tokens; cannot use a single-token readout")
            self.answer_ids.append(ids[0])
        weights = Path(adapter) / "adapter_model.safetensors" if adapter else None
        self.meta = {
            "adapter_sha256": hashlib.sha256(weights.read_bytes()).hexdigest() if weights and weights.exists() else None,
            "model": model_id,
            "revision": None,  # ponytail: pin a revision once a base is chosen for a release
            "adapter": adapter,
            "device": device,
            "dtype": dtype,
            "quantize": quantize,
            "prompt": "challenger-state-first-v1",
            "prompt_sha": hashlib.sha256(INSTRUCTION.encode()).hexdigest()[:12],
            "truncation": "none",
            "max_length": max_length,
        }

    def base(self):
        return self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model

    def tokens(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    @lru_cache(maxsize=4)  # noqa: B019 one request's state is rendered once, not once per question
    def root(self, state):
        """-> (root token ids, template tail, images ()). Root = instruction + document up to "Question: "."""
        parts = (state,) if isinstance(state, str) else state
        if any(is_image(p) for p in parts):
            raise ValidationError("state: images are not supported on the Gemma 4 base yet (text only)")
        marker = "CVS_D1_QUESTION_BOUNDARY_7ee30"
        rendered = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": "Document:\n" + "\n".join(parts) + "\nQuestion: " + marker},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # the readout is the first answer token: no thinking block before it
        )
        before, after = rendered.rsplit(marker, 1)
        return self.tokens(before), after, ()

    def entry(self, state, q):
        """Root (self.root); one branch per candidate (binary: the answer "Yes"). Same layout as Qwen35Scorer.entry."""
        answers = ["Yes"] if q.type == "binary" else [c.description for c in q.candidates]
        root, after, images = self.root(state)
        head = self.tokens(q.instruction + "\nProposed answer:")
        branches = [head + self.tokens(" " + a + after) for a in answers]
        e = {"root": root, "branches": branches, "n": len(answers), "images": images, "state": state}
        e["length"] = max(len(root) + len(b) for b in branches)
        if e["length"] > self.max_length:
            raise InputTooLong([(0, e["length"])], self.max_length)
        return e

    def readout(self, hidden):
        b = self.base()
        z = torch.nn.functional.linear(hidden.float(), b.get_output_embeddings().weight[self.answer_ids].float())
        cap = getattr(b.config, "final_logit_softcapping", None)
        if cap:
            z = cap * torch.tanh(z / cap)
        return z[..., 0] - z[..., 1]

    def decoder(self):
        return self.base().model

    def score_trees(self, trees, grad_checkpoint=True):
        """Leaf scores (z_yes - z_no) of build_tree dicts, in leaf order: every leaf as its standalone sequence, right
        padded (causal attention: padding after the last token changes nothing), in batches of max_batch_tokens."""
        seqs = [[t["ids"][i] for i in p] for t in trees for p in leaf_paths(t)]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        dec, out, cur = self.decoder(), [None] * len(seqs), []

        def run(batch):
            n = max(len(seqs[i]) for i in batch)
            ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
            mask = torch.zeros((len(batch), n), dtype=torch.long)
            for r, i in enumerate(batch):
                ids[r, : len(seqs[i])], mask[r, : len(seqs[i])] = torch.tensor(seqs[i]), 1
            h = dec(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), use_cache=False).last_hidden_state
            last = h[torch.arange(len(batch)), torch.tensor([len(seqs[i]) - 1 for i in batch])]
            for r, i in enumerate(batch):
                out[i] = last[r]

        for i in order:
            if cur and (len(cur) + 1) * len(seqs[i]) > self.max_batch_tokens:
                run(cur)
                cur = []
            cur.append(i)
        if cur:
            run(cur)
        return self.readout(torch.stack(out))
