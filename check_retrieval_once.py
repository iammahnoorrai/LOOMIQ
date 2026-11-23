from src.retrieve_chunks import retrieve_chunks
from src.evidence_validation import validate_retrieved_evidence
from src.query_normalization import normalize_query


TEST_CASES = [
    {
        "name": "Yarn breakage",
        "query": "What causes excessive yarn brakage in ring-spinning machinery?",
        "expected": "sufficient",
    },
    {
        "name": "Yarn hairiness",
        "query": "What causes excessive yarn hairiness in ring-spinning machinery?",
        "expected": "sufficient",
    },
    {
        "name": "Spindle vibration",
        "query": "What causes excessive spindle vibration in ring-spinning machinery?",
        "expected": "insufficient",
    },
]


def run_test(test):

    query = normalize_query(test["query"])

    print("\n" + "=" * 90)
    print(f"TEST: {test['name']}")
    print(f"QUERY: {query}")
    print("=" * 90)

    evidence = retrieve_chunks(
        query=query,
        top_k=8,
        rerank=True,
        candidate_k=30,
    )

    print(f"\nRetrieved passages: {len(evidence)}")

    for index, item in enumerate(evidence, start=1):

        print(f"\n[{index}] Similarity: {item['similarity']:.4f}")
        print(f"Technical score: {item.get('technical_relevance_score', 0)}")
        print(f"Source: {item['source_file']}")
        print(f"Page: {item['pdf_page']}")
        print(f"Chunk: {item['chunk_id']}")
        print("-" * 80)
        print(item["text"][:700])

    validation = validate_retrieved_evidence(
        query,
        evidence,
    )

    actual = validation["sufficiency_status"]
    expected = test["expected"]

    print("\nVALIDATION")
    print(f"Domain: {validation['domain_status']}")
    print(f"Relevance: {validation['relevance_status']}")
    print(f"Sufficiency: {actual}")
    print(f"Accepted passages: {len(validation['accepted_evidence'])}")
    print(f"Reason: {validation['sufficiency_reason']}")

    passed = actual == expected

    print("\nRESULT:", "PASS" if passed else "FAIL")

    return passed


def main():

    print("\nLOOMIQ RETRIEVAL VALIDATION")
    print("=" * 90)

    results = []

    for test in TEST_CASES:

        try:
            results.append(run_test(test))

        except Exception as exc:

            print(f"\nERROR: {type(exc).__name__}: {exc}")
            results.append(False)

    print("\n" + "=" * 90)
    print("FINAL RESULTS")
    print("=" * 90)

    for test, passed in zip(TEST_CASES, results):
        print(
            f"{test['name']}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print(
        f"\nPassed: {sum(results)}/{len(results)}"
    )

    if all(results):
        print("\nALL TESTS PASSED.")
    else:
        print("\nTESTS FAILED. Review the results above.")


if __name__ == "__main__":
    main()