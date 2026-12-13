from lcb_runner.lm_styles import LMStyle, LanguageModel


def merge_eval_results(previous, current, previous_size: int, current_size: int):
    """Keep per-problem metrics in the same order as the appended eval_all rows."""
    old_scores, new_scores = previous[0], current[0]

    def append_indexed(old, new):
        # JSON turns saved indexes into strings, and every batch starts at zero.
        rows = {int(i): value for i, value in old.items()}
        rows.update({previous_size + int(i): value for i, value in new.items()})
        return rows

    # A pass@k is defined for the combined run only if both batches support k.
    scores = {
        key: (previous_size * old_scores[key] + current_size * value)
        / (previous_size + current_size)
        for key, value in new_scores.items()
        if key != "detail" and key in old_scores
    }
    if "detail" in new_scores:
        scores["detail"] = {
            key: append_indexed(old_scores["detail"][key], values)
            for key, values in new_scores["detail"].items()
            if key in old_scores["detail"]
        }

    merged = [scores, append_indexed(previous[1], current[1])]
    if len(current) == 3:
        merged.append(previous[2] + current[2])
    return merged


def build_runner(args, model: LanguageModel):
    if model.model_style == LMStyle.OpenAIChat:
        from lcb_runner.runner.oai_runner import OpenAIRunner

        return OpenAIRunner(args, model)
    if model.model_style in [LMStyle.OpenAIReason, LMStyle.OpenAIReasonPreview]:
        from lcb_runner.runner.oai_runner import OpenAIRunner

        return OpenAIRunner(args, model)
    if model.model_style in [LMStyle.Gemini, LMStyle.GeminiThinking]:
        from lcb_runner.runner.gemini_runner import GeminiRunner

        return GeminiRunner(args, model)
    if model.model_style in [LMStyle.Claude3, LMStyle.Claude3Thinking]:
        from lcb_runner.runner.claude3_runner import Claude3Runner

        return Claude3Runner(args, model)
    if model.model_style == LMStyle.Claude:
        from lcb_runner.runner.claude_runner import ClaudeRunner

        return ClaudeRunner(args, model)
    if model.model_style == LMStyle.MistralWeb:
        from lcb_runner.runner.mistral_runner import MistralRunner

        return MistralRunner(args, model)
    if model.model_style == LMStyle.CohereCommand:
        from lcb_runner.runner.cohere_runner import CohereRunner

        return CohereRunner(args, model)
    if model.model_style == LMStyle.DeepSeekAPI:
        from lcb_runner.runner.deepseek_runner import DeepSeekRunner

        return DeepSeekRunner(args, model)
    if model.model_style == LMStyle.DeepSeekAPI:
        from lcb_runner.runner.deepseek_runner import DeepSeekRunner

        return DeepSeekRunner(args, model)
    if model.model_style == LMStyle.Grok:
        from lcb_runner.runner.grok_runner import GrokRunner

        return GrokRunner(args, model)
    if model.model_style == LMStyle.TogetherAI:
        from lcb_runner.runner.together_runner import TogetherAIRunner

        return TogetherAIRunner(args, model)
    if "/fireworks/" in model.model_name:
        from lcb_runner.runner.fireworks_runner import FireWorksRunner

        return FireWorksRunner(args, model)
    elif model.model_style in []:
        raise NotImplementedError(
            f"Runner for language model style {model.model_style} not implemented yet"
        )
    else:
        from lcb_runner.runner.vllm_runner import VLLMRunner

        return VLLMRunner(args, model)
