import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.data_loader import OUT, prepare
from shared.vector_store import build, fingerprint, restore, search
from shared.llm_provider import DISCLAIMER, answer, context, provider
from shared.embeddings import encode, load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "build", "ask"])
    parser.add_argument("questions", nargs="*")
    parser.add_argument("--size", type=int, choices=[500, 5000], default=500)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--context-tokens", type=int, default=2048)
    parser.add_argument("--confirm-free", action="store_true",
                        help="Confirm you verified this model and account are eligible for free use")
    args = parser.parse_intermixed_args()
    if args.action == "prepare":
        return prepare()
    if args.action == "build":
        return build(args.size)
    if not args.questions:
        parser.error("Provide a question")
    index, items = restore(OUT / f"{args.size}.json", fingerprint(args.size))
    model = load()
    backend = None
    if args.generate:
        try:
            backend = provider(free_verified=args.confirm_free)
            print("Verified available model", backend.model)
        except ValueError as error:
            print(error, "Retrieval only.")
    for question in args.questions:
        start = time.perf_counter()
        vector = encode(model, ["query: " + question])
        hits, elapsed = search(index, items, vector, args.top_k)
        total = (time.perf_counter() - start) * 1000
        print(question, f"FAISS {elapsed:.3f} ms, query plus search {total:.3f} ms")
        print("Candidate evidence. Similarity does not establish relevance or eligibility.")
        prompt, labels = context(question, hits, model.tokenizer, args.context_tokens)
        for chunk, score in hits:
            r = chunk.record
            print(r.campaign, r.record_id, r.make, r.model, r.year or "unknown", r.component, round(score, 5))
            print("NHTSA-" + chunk.id, "source", r.source, "SHA-256", r.sha256, "line", r.line)
            print(chunk.text)
        if backend:
            try:
                print(answer(backend, prompt, labels).model_dump_json())
                if labels:
                    print("Generation seconds", backend.elapsed, "usage", backend.usage)
            except ValueError as error:
                print(error)
        print(DISCLAIMER)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
