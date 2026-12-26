"""Local-only Phase 3 entry points."""
import argparse
import json

from shared.conversation import Session
from shared.corrective import correct, CorrectionOptions
from shared.graph import RecallGraph, GraphOptions
from shared.llm_provider import DISCLAIMER
from shared.multilingual import multilingual, LanguageOptions
from shared.retrieval import Filters, Options, Retriever


def emit(result):
    print(json.dumps(dict(result, disclaimer=DISCLAIMER), ensure_ascii=False))


def main(mode):
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="*" if mode == "conversation" else "+")
    parser.add_argument("--size", type=int, choices=[500, 5000], default=5000)
    parser.add_argument("--top-k", type=int, default=3)
    for name in Filters.model_fields:
        flag = "--" + name.replace("_", "-")
        if name == "unknown_year":
            parser.add_argument(flag, action="store_true")
        else:
            parser.add_argument(flag)
    if mode == "multilingual":
        parser.add_argument("--language", choices=["en", "ml", "hi"], default="en")
        parser.add_argument("--method", choices=["dense", "hybrid"], default="dense")
    if mode == "graph":
        parser.add_argument("--depth", type=int, default=2)
        parser.add_argument("--candidates", type=int, default=12)
        parser.add_argument("--seeds", type=int, default=2)
    if mode == "conversation":
        parser.add_argument("--history", type=int, default=5)
    if mode == "corrective":
        parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_intermixed_args()
    try:
        options = Options(top_k=args.top_k)
        filters = Filters(**{name: getattr(args, name) for name in Filters.model_fields})
        engine = Retriever(args.size, sparse=getattr(args, "method", "") != "dense")
        if mode == "conversation":
            session = Session(engine, options, args.history)
            turns = iter(args.questions)
            while True:
                try:
                    question = next(turns) if args.questions else input("Recall> ")
                except (EOFError, StopIteration, KeyboardInterrupt):
                    break
                if question == "/quit":
                    break
                if question == "/reset":
                    session.reset()
                    emit({"status": "reset"})
                    continue
                try:
                    emit(session.ask(question, filters))
                except ValueError as error:
                    emit({"status": "invalid_question", "reason": str(error)})
            return
        if mode == "graph":
            graph = RecallGraph(engine)
            limits = GraphOptions(depth=args.depth, candidates=args.candidates, seeds=args.seeds)
        for question in args.questions:
            if mode == "graph":
                result = graph.search(question, options, filters, limits)
            elif mode == "multilingual":
                settings = LanguageOptions(language=args.language, method=args.method)
                result = multilingual(engine, question, options, filters, settings)
            else:
                result = correct(engine, question, options, filters,
                                 CorrectionOptions(attempts=args.attempts))
            emit(result)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
