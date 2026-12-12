"""Optional local text generation, with explicit separation from checked claims."""

from cognition.investigator import parse_question


class LocalChat:
    def __init__(self, folder):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False
        )
        self.decoder = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).eval()

    def reply(self, agent, scope, prompt, model=None):
        if not prompt.strip():
            raise ValueError("Enter a question")
        try:
            parse_question(prompt)
        except ValueError:
            pass
        else:
            return agent.investigate(scope, prompt, model)
        # Restrict context to the active scope. Older inferred answers can become stale.
        lines = []
        for kind, relation in (("order", "comes before"), ("size", "is smaller than")):
            for a, b in agent._facts(scope, kind):
                lines.append(f"{a} {relation} {b}.")
        notes = " ".join(lines[:16])
        messages = [
            {
                "role": "system",
                "content": "Answer briefly in plain language. If uncertain, say so.",
            }
        ]
        if notes:
            prompt = "Current observations: " + notes + "\nQuestion: " + prompt
        messages.append({"role": "user", "content": prompt})
        tokens = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if tokens.shape[1] > 1024:
            raise ValueError("Shorten the prompt to fit the local context")
        response = self.decoder.generate(
            input_ids=tokens,
            attention_mask=tokens.new_ones(tokens.shape),
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(
            response[0, tokens.shape[1] :], skip_special_tokens=True
        ).strip()
        return {"unverified_draft": text}
