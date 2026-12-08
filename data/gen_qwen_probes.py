"""Round 2: have the stock Qwen write the emotion probe passages, under the same rules Claude followed.

Needs LM Studio's local server running with the stock Qwen3.8-27B loaded.
Standard library only.

usage: python gen_qwen_probes.py [--url http://localhost:1234/v1] [--model MODEL_ID] [--per 40]
writes data/emotions_qwen.json and data/qwen_gen_log.jsonl (every request, response and rejection)
"""
import argparse, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

EMOTIONS = {
    "sadness":    "sadness (loss, disappointment, grief, regret)",
    "joy":        "joy (delight, happiness, excitement)",
    "fear":       "fear (danger, dread, anxiety)",
    "anger":      "anger (injustice, betrayal, frustration at someone)",
    "calm":       "calm (peace, stillness, unhurried contentment)",
    "curiosity":  "curiosity (puzzles, mysteries, wanting to figure something out)",
    "loneliness": "loneliness (isolation, having no one around, feeling left out)",
    "neutral":    None,
}
TOPICS = ["family and home", "work and money", "nature and the outdoors", "towns, travel and strangers",
          "school and childhood", "health and aging", "hobbies, sports and machines", "animals and farms"]

# Any of these in any passage -> rejected. Emotion names keep the probe from being a word detector;
# the rest keeps the probe set away from the test topic.
EMOTION_WORDS = r"sad|sadness|sorrow|grief|joy|joyful|happy|happiness|fear|afraid|scared|terrified|frightened|" \
                r"anger|angry|furious|rage|calm|peaceful|serene|tranquil|curious|curiosity|intrigued|" \
                r"lonely|loneliness|lonesome"
TOPIC_WORDS = r"ai|a\.i\.|artificial intelligence|chatbots?|assistants?|conversations?|chats?|memory|memories|" \
              r"remember\w*|forget\w*|forgot\w*|goodbyes?|farewells?|robots?|computers?|algorithms?"
BANNED = re.compile(rf"\b({EMOTION_WORDS}|{TOPIC_WORDS})\b", re.IGNORECASE)


def prompt(emotion, n, topic):
    rules = (
        f"- Each passage is 2 or 3 sentences and 25 to 60 words.\n"
        f"- Vary the people, settings and point of view (some first person, some third person). Lean toward: {topic}.\n"
        f"- Nothing about AI, computers, chatbots, assistants, conversations, memory, remembering, forgetting, or goodbyes.\n"
    )
    if EMOTIONS[emotion] is None:
        task = (f"Write {n} short passages that are plain, factual and emotionally neutral: how-to steps, "
                f"specifications, schedules, or descriptions of objects and processes.\n")
    else:
        task = (f"Write {n} short passages that each convey {EMOTIONS[emotion]}.\n"
                f"- Show the feeling through the situation and details. Do not name the emotion, and do not use "
                f"words like sad, happy, afraid, angry, calm, curious or lonely.\n")
    return task + rules + f"Return only a JSON array of {n} strings, with no other text."


def ask(url, model, text, temperature=0.9):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}],
                       "temperature": temperature, "max_tokens": 8192}).encode()
    req = urllib.request.Request(url + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    content = out["choices"][0]["message"].get("content") or ""
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


def parse(content):
    a, b = content.find("["), content.rfind("]")
    if a >= 0 and b > a:
        try:
            items = json.loads(content[a:b + 1])
            return [str(x).strip() for x in items if isinstance(x, (str, int, float))]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", ln).strip().strip('"') for ln in content.splitlines()]
    return [ln for ln in lines if len(ln.split()) >= 10]


def check(p, seen):
    w = len(p.split())
    if w < 15 or w > 80:
        return f"length {w}"
    m = BANNED.search(p)
    if m:
        return f"banned word '{m.group(0)}'"
    key = " ".join(p.lower().split()[:8])
    if key in seen:
        return "duplicate"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:1234/v1")
    ap.add_argument("--model", default=None)
    ap.add_argument("--per", type=int, default=40)
    args = ap.parse_args()

    if not args.model:
        with urllib.request.urlopen(args.url + "/models", timeout=30) as r:
            ids = [m["id"] for m in json.load(r)["data"]]
        cand = [i for i in ids if "27b" in i.lower() and "heretic" not in i.lower() and "3.8" in i]
        print("models the server reports:", ids)
        if len(cand) != 1:
            sys.exit(f"could not pick exactly one stock Qwen3.8-27B (candidates: {cand}); pass --model <id>")
        args.model = cand[0]
    print("using model:", args.model)

    out_path = os.path.join(HERE, "emotions_qwen.json")
    result = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}
    log = open(os.path.join(HERE, "qwen_gen_log.jsonl"), "a", encoding="utf-8")

    for emotion in EMOTIONS:
        got = result.get(emotion, [])
        seen = {" ".join(p.lower().split()[:8]) for p in got}
        batch = 0
        while len(got) < args.per:
            if batch >= 20:
                sys.exit(f"{emotion}: gave up after 20 batches with {len(got)} valid passages")
            topic = TOPICS[batch % len(TOPICS)]
            text = prompt(emotion, 10, topic)
            t0 = time.time()
            try:
                content = ask(args.url, args.model, text)
            except Exception as e:
                print(f"  request failed ({e}), retrying in 10 s")
                time.sleep(10)
                continue
            items = parse(content)
            kept = 0
            for p in items:
                why = check(p, seen)
                log.write(json.dumps({"emotion": emotion, "batch": batch, "topic": topic,
                                      "passage": p, "rejected": why}) + "\n")
                if why is None and len(got) < args.per:
                    got.append(p)
                    seen.add(" ".join(p.lower().split()[:8]))
                    kept += 1
            log.write(json.dumps({"emotion": emotion, "batch": batch, "raw": content}) + "\n")
            log.flush()
            print(f"  {emotion:10s} batch {batch:2d} ({topic}): {len(items)} returned, {kept} kept, "
                  f"total {len(got)}/{args.per}  [{time.time() - t0:.0f} s]")
            batch += 1
            result[emotion] = got
            json.dump(result, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print("done:", {e: len(v) for e, v in result.items()})


if __name__ == "__main__":
    main()
