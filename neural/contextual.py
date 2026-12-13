"""Optional local mean-pooled sentence embeddings for short passages."""

import torch
from torch.nn.functional import normalize


class SentenceSearch:
    def __init__(self, folder):
        from transformers import AutoModel, AutoTokenizer

        options = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(folder, **options)
        self.net = AutoModel.from_pretrained(
            folder, use_safetensors=True, **options
        ).eval()

    @torch.inference_mode()
    def encode(self, texts):
        vectors = []
        for start in range(0, len(texts), 8):
            batch = self.tokenizer(
                texts[start : start + 8],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            hidden = self.net(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors.append(normalize((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)))
        return torch.cat(vectors)

    def scores(self, query, texts):
        encoded = self.encode([query, *texts])
        return (encoded[1:] @ encoded[0]).tolist()
