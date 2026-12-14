"""Post-hoc guarded follow-up on the dev pilot. No gold clear question is read."""
from pilot_visual_review import Path, argparse, inputs, json, direct, replace, save, ThreadPoolExecutor
from egomemory.official_egorag import SiliconFlow, QWEN
from egomemory.visual_review import guarded_followup, same_intent, clarified_input

def rewrite(q, followup, reply, api, d):
    prompt = f"Question: {q.question}\nFollow-up: {followup}\nUser reply: {reply}"
    rewritten, _ = api.complete(QWEN, "Rewrite the original question as a single standalone English "
        "question incorporating the user reply to identify the intended object, time, action or scope. "
        "Keep the user's first-person perspective. Do not answer it. Preserve all distinguishing "
        "details and add none. Output only the rewritten question.", prompt, 120)
    valid = same_intent(q.question, rewritten["text"])
    save(d / "rewrite" / (q.question_id + ".json"),
         {"ask": followup, "question": rewritten["text"], "intent_ok": valid})
    updated = replace(q, question=rewritten["text"]) if valid else clarified_input(q, reply)
    direct(updated, d, "resolved")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "dev_root", "directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    d = args.directory
    api = SiliconFlow(d / "text_cache")
    with ThreadPoolExecutor(2) as pool:
        tasks = []
        for kind,q,a in inputs(args.archive,args.dev_root):
            if kind != "dialog":
                continue
            proposal = json.loads((d / "router" / (q.question_id + ".json")).read_text(encoding="utf8"))
            request = guarded_followup(q.question, proposal["ask"])
            if request:
                tasks.append(pool.submit(rewrite, q, request, a["clarification_reply"], api, d))
        for task in tasks:
            task.result()
