from __future__ import annotations

import types
from typing import Dict, Iterable, List

from ragkb.config import Settings
from ragkb.runtime_cache import RERANK_CACHE, make_cache_key


_FLAG_RERANKER = None
_FLAG_RERANKER_MODEL = None


def _is_roberta_like_tokenizer(tokenizer) -> bool:
    return "roberta" in tokenizer.__class__.__name__.lower()


def _normalize_truncation_strategy(truncation) -> str:
    if truncation in (None, False, "do_not_truncate"):
        return "do_not_truncate"
    if truncation is True:
        return "longest_first"
    return str(truncation)


def _num_special_tokens_to_add_compat(tokenizer, pair: bool) -> int:
    if hasattr(tokenizer, "num_special_tokens_to_add"):
        try:
            return int(tokenizer.num_special_tokens_to_add(pair=pair))
        except Exception:
            pass
    if _is_roberta_like_tokenizer(tokenizer):
        return 4 if pair else 2
    return 3 if pair else 2


def _build_inputs_with_special_tokens_compat(tokenizer, ids, pair_ids=None):
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        try:
            return tokenizer.build_inputs_with_special_tokens(ids, pair_ids)
        except Exception:
            pass

    cls_token_id = getattr(tokenizer, "cls_token_id", None)
    sep_token_id = getattr(tokenizer, "sep_token_id", None)
    if cls_token_id is None:
        cls_token_id = getattr(tokenizer, "bos_token_id", None)
    if sep_token_id is None:
        sep_token_id = getattr(tokenizer, "eos_token_id", None)
    if cls_token_id is None or sep_token_id is None:
        raise AttributeError(f"{tokenizer.__class__.__name__} is missing special token ids required for reranker compatibility")

    if pair_ids is None:
        return [cls_token_id] + list(ids) + [sep_token_id]
    if _is_roberta_like_tokenizer(tokenizer):
        return [cls_token_id] + list(ids) + [sep_token_id, sep_token_id] + list(pair_ids) + [sep_token_id]
    return [cls_token_id] + list(ids) + [sep_token_id] + list(pair_ids) + [sep_token_id]


def _create_token_type_ids_from_sequences_compat(tokenizer, ids, pair_ids=None):
    if hasattr(tokenizer, "create_token_type_ids_from_sequences"):
        try:
            return tokenizer.create_token_type_ids_from_sequences(ids, pair_ids)
        except Exception:
            pass

    if pair_ids is None or _is_roberta_like_tokenizer(tokenizer):
        return [0] * len(_build_inputs_with_special_tokens_compat(tokenizer, ids, pair_ids))
    return [0] * (len(ids) + 2) + [1] * (len(pair_ids) + 1)


def _truncate_sequences_compat(ids, pair_ids, num_tokens_to_remove: int, truncation_strategy: str):
    if num_tokens_to_remove <= 0:
        return list(ids), None if pair_ids is None else list(pair_ids), []

    truncated_ids = list(ids)
    truncated_pair_ids = None if pair_ids is None else list(pair_ids)
    overflowing_tokens = []

    if truncation_strategy == "only_second" and truncated_pair_ids is not None:
        overflowing_tokens = truncated_pair_ids[-num_tokens_to_remove:]
        truncated_pair_ids = truncated_pair_ids[:-num_tokens_to_remove]
        return truncated_ids, truncated_pair_ids, overflowing_tokens

    if truncation_strategy == "only_first":
        overflowing_tokens = truncated_ids[-num_tokens_to_remove:]
        truncated_ids = truncated_ids[:-num_tokens_to_remove]
        return truncated_ids, truncated_pair_ids, overflowing_tokens

    if truncation_strategy == "longest_first":
        while num_tokens_to_remove > 0:
            if truncated_pair_ids is not None and len(truncated_pair_ids) > len(truncated_ids) and truncated_pair_ids:
                overflowing_tokens.insert(0, truncated_pair_ids.pop())
            elif truncated_ids:
                overflowing_tokens.insert(0, truncated_ids.pop())
            elif truncated_pair_ids:
                overflowing_tokens.insert(0, truncated_pair_ids.pop())
            else:
                break
            num_tokens_to_remove -= 1
        return truncated_ids, truncated_pair_ids, overflowing_tokens

    return truncated_ids, truncated_pair_ids, overflowing_tokens


def _prepare_for_model_compat(
    self,
    ids,
    pair_ids=None,
    add_special_tokens: bool = True,
    padding=False,
    truncation=None,
    max_length=None,
    stride: int = 0,
    pad_to_multiple_of=None,
    padding_side=None,
    return_tensors=None,
    return_token_type_ids=None,
    return_attention_mask=None,
    return_overflowing_tokens: bool = False,
    return_special_tokens_mask: bool = False,
    return_offsets_mapping: bool = False,
    return_length: bool = False,
    verbose: bool = True,
    prepend_batch_axis: bool = False,
    **kwargs,
):
    from transformers.tokenization_utils_base import BatchEncoding

    pair = pair_ids is not None
    len_ids = len(ids)
    len_pair_ids = len(pair_ids) if pair else 0
    truncation_strategy = _normalize_truncation_strategy(truncation)

    if return_token_type_ids and not add_special_tokens:
        raise ValueError(
            "Asking to return token_type_ids while setting add_special_tokens to False results in an undefined behavior."
        )

    if return_overflowing_tokens and truncation_strategy == "longest_first" and pair:
        raise ValueError(
            "Not possible to return overflowing tokens for pair of sequences with longest_first truncation."
        )

    if return_token_type_ids is None:
        return_token_type_ids = "token_type_ids" in self.model_input_names
    if return_attention_mask is None:
        return_attention_mask = "attention_mask" in self.model_input_names

    encoded_inputs = {}
    total_len = len_ids + len_pair_ids + (_num_special_tokens_to_add_compat(self, pair=pair) if add_special_tokens else 0)

    overflowing_tokens = []
    if truncation_strategy != "do_not_truncate" and max_length and total_len > max_length:
        ids, pair_ids, overflowing_tokens = _truncate_sequences_compat(
            ids,
            pair_ids,
            num_tokens_to_remove=total_len - max_length,
            truncation_strategy=truncation_strategy,
        )

    if return_overflowing_tokens:
        encoded_inputs["overflowing_tokens"] = overflowing_tokens
        encoded_inputs["num_truncated_tokens"] = total_len - max_length

    if add_special_tokens:
        sequence = _build_inputs_with_special_tokens_compat(self, ids, pair_ids)
        token_type_ids = _create_token_type_ids_from_sequences_compat(self, ids, pair_ids)
    else:
        sequence = ids + pair_ids if pair else ids
        token_type_ids = [0] * len(ids) + ([0] * len(pair_ids) if pair else [])

    encoded_inputs["input_ids"] = sequence
    if return_token_type_ids:
        encoded_inputs["token_type_ids"] = token_type_ids
    if return_special_tokens_mask:
        if add_special_tokens:
            encoded_inputs["special_tokens_mask"] = self.get_special_tokens_mask(ids, pair_ids)
        else:
            encoded_inputs["special_tokens_mask"] = [0] * len(sequence)

    if hasattr(self, "_eventual_warn_about_too_long_sequence"):
        self._eventual_warn_about_too_long_sequence(encoded_inputs["input_ids"], max_length, verbose)

    if return_attention_mask:
        encoded_inputs["attention_mask"] = [1] * len(encoded_inputs["input_ids"])

    if padding not in (None, False, "do_not_pad") and hasattr(self, "pad"):
        encoded_inputs = self.pad(
            encoded_inputs,
            max_length=max_length,
            padding=padding,
            pad_to_multiple_of=pad_to_multiple_of,
            padding_side=padding_side,
            return_attention_mask=return_attention_mask,
        )

    if return_length:
        encoded_inputs["length"] = len(encoded_inputs["input_ids"])

    return BatchEncoding(encoded_inputs, tensor_type=return_tensors, prepend_batch_axis=prepend_batch_axis)


def _ensure_flagembedding_tokenizer_compat(reranker, model_name_or_path: str):
    tokenizer = getattr(reranker, "tokenizer", None)
    if tokenizer is None or hasattr(tokenizer, "prepare_for_model"):
        return reranker

    from transformers import AutoTokenizer

    # FlagEmbedding can return a slow XLM-R tokenizer while later assuming the fast API.
    try:
        fast_tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    except Exception:
        fast_tokenizer = None

    if fast_tokenizer is not None and hasattr(fast_tokenizer, "prepare_for_model"):
        reranker.tokenizer = fast_tokenizer
        return reranker

    tokenizer.prepare_for_model = types.MethodType(_prepare_for_model_compat, tokenizer)
    return reranker


def _get_flagembedding_reranker(settings: Settings):
    global _FLAG_RERANKER, _FLAG_RERANKER_MODEL
    model_name_or_path = settings.resolved_reranker_model()
    if _FLAG_RERANKER is None or _FLAG_RERANKER_MODEL != model_name_or_path:
        from FlagEmbedding import FlagReranker

        _FLAG_RERANKER = FlagReranker(model_name_or_path, use_fp16=False)
        _ensure_flagembedding_tokenizer_compat(_FLAG_RERANKER, model_name_or_path)
        _FLAG_RERANKER_MODEL = model_name_or_path
    return _FLAG_RERANKER


def _rerank_with_flagembedding(query: str, results: List[Dict], settings: Settings) -> List[Dict]:
    model = _get_flagembedding_reranker(settings)
    pairs = [[query, str(result.get("content", ""))] for result in results]
    scores = model.compute_score(pairs)
    reranked: List[Dict] = []
    for result, rerank_score in zip(results, scores):
        updated = dict(result)
        updated["rerank_score"] = round(float(rerank_score), 4)
        reranked.append(updated)
    reranked.sort(key=lambda item: (item.get("rerank_score", 0.0), item.get("score", 0.0)), reverse=True)
    return reranked


def _build_rerank_cache_key(query: str, results: List[Dict], settings: Settings) -> str:
    signatures = []
    for result in results:
        signatures.append(
            {
                "source": result.get("source"),
                "chunk_id": result.get("chunk_id"),
                "score": result.get("score"),
                "content": str(result.get("content", "")),
            }
        )
    return make_cache_key(
        "rerank",
        settings.reranker_provider,
        settings.resolved_reranker_model(),
        query,
        signatures,
    )


def rerank_results(query: str, results: Iterable[Dict], settings: Settings) -> List[Dict]:
    materialized = list(results)
    if settings.rerank_cache_enabled:
        cache_key = _build_rerank_cache_key(query, materialized, settings)
        cached = RERANK_CACHE.get(cache_key)
        if cached is not None:
            return cached
    if settings.reranker_provider != "flagembedding":
        raise RuntimeError(f"Unsupported reranker provider: {settings.reranker_provider}")
    reranked = _rerank_with_flagembedding(query, materialized, settings)
    if settings.rerank_cache_enabled:
        RERANK_CACHE.set(
            cache_key,
            reranked,
            ttl_seconds=settings.rerank_cache_ttl_seconds,
            max_entries=settings.rerank_cache_max_entries,
        )
    return reranked
