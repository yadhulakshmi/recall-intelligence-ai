import argparse
import json

from shared import llm_provider
from shared.retrieval import Filters, Options, Retriever


def main(mode):
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--size", type=int, choices=(500, 5000), default=5000)
    for name in Options.model_fields:
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in Filters.model_fields:
        flag = "--" + name.replace("_", "-")
        if name == "unknown_year":
            parser.add_argument(flag, action="store_true")
        else:
            parser.add_argument(flag)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--confirm-free", action="store_true")
    if mode == "filtered":
        parser.add_argument("--dense", action="store_true")
    if mode == "hybrid":
        parser.add_argument("--bm25", action="store_true")
    if mode == "multi":
        parser.add_argument("--llm-expand", action="store_true")
        parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    values = {k: v for k, v in vars(args).items() if v is not None}
    try:
        options = Options(**{k: values[k] for k in Options.model_fields if k in values})
        filters = Filters(**{k: values[k] for k in Filters.model_fields if k in values})
        if values.get("dense"):
            mode = "filtered-dense"
        if values.get("bm25"):
            mode = "bm25"
        if mode == "rerank" or values.get("rerank"):
            if options.pool < options.top_k:
                raise ValueError("Pool must cover top K")
        if (args.generate or values.get("llm_expand")) and not args.confirm_free:
            raise ValueError("Explicit free-use confirmation required")
        engine = Retriever(args.size, dense=mode != "bm25" or args.generate,
                           sparse=mode != "filtered-dense",
                           cross=mode == "rerank" or values.get("rerank", False))
        backend = None
        if args.generate or values.get("llm_expand"):
            backend = llm_provider.provider(free_verified=True)
        result = engine.retrieve(args.question, mode, options, filters,
                                 provider=backend if values.get("llm_expand") else None,
                                 rescore=values.get("rerank", False))
        result["disclaimer"] = llm_provider.DISCLAIMER
        if args.generate:
            hits = [(engine.items_by_id[e["chunk"]["id"]], e["score"])
                    for e in result["evidence"]]
            prompt, labels = llm_provider.context(args.question, hits, engine.model.tokenizer)
            result["answer"] = llm_provider.answer(backend, prompt, labels).model_dump()
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
