"""Ask the assistant a fixed set of questions against a running llama-server and print what it did.

    uv run python scripts/smoke_test.py            # needs the model running (python run.py, or llama-server on :8091)
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.agent import Agent  # noqa: E402
from app.llm import LlamaServer  # noqa: E402
from app.packs import PackManager  # noqa: E402

QUESTIONS = ["What is the capital of Australia?", "who is Warren Buffett?", "Hi! What can you do?",
             "When did the Berlin Wall fall?", "Who was the first person to walk on Mars?",
             "How do bees make honey?", "What is the population of Tokyo?", "Who wrote Pride and Prejudice?"]

llm = LlamaServer("unused", port=8091)
assert llm.alive(), "start the model first"
agent = Agent(llm, PackManager("packs"))
history = []
for q in sys.argv[1:] or QUESTIONS:
    t0, searches, done = time.time(), [], None
    for ev in agent.run(history, q):
        if ev["type"] == "search":
            searches.append(ev["query"])
        elif ev["type"] == "done":
            done = ev
    print(f"Q: {q}  ({time.time() - t0:.1f}s)  searched: {searches}")
    print("A:", done["answer"].replace("\n", " ")[:400], "\n")
    history += [{"role": "user", "content": q}, {"role": "assistant", "content": done["answer"]}]
