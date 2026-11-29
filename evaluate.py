"""Small synthetic retrieval smoke test; not a measure of model quality."""
from app import retrieve, split_evidence

CASES = [
    ("Built a Python retrieval API.\n\nMaintained a retail inventory.", "Python retrieval API", "resume-1"),
    ("Managed support tickets.\n\nBuilt a FastAPI service for document search.", "FastAPI document search", "resume-2"),
    ("Developed a React interface.\n\nDeployed Docker containers on cloud infrastructure.", "Docker cloud deployment", "resume-2"),
]

def main():
    passed = 0
    for text, query, expected in CASES:
        actual = retrieve(split_evidence(text, "resume"), query, 1)[0]["id"]
        passed += actual == expected
        print(f"{'PASS' if actual == expected else 'FAIL'} query={query!r} expected={expected} got={actual}")
    print(f"Synthetic retrieval smoke test: {passed}/{len(CASES)}")
    if passed != len(CASES):
        raise SystemExit(1)

if __name__ == '__main__':
    main()
