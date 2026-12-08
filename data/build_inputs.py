"""Builds the probe-extract input files.

probes_claude.txt / probes_claude_labels.tsv
    320 emotion passages (8 categories x 40), each wrapped as the assistant's reply
    to the same neutral request, span = the passage.

test.txt / test_labels.tsv
    264 conversations = 8 contexts x 3 endings x 11 target sentences.
    Only the marked target sentence is pooled. Everything before it is identical
    across the 11 sentences within a context x ending cell, so any difference in the
    readings comes from the sentence itself.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from emotions_a import SADNESS, JOY, FEAR, ANGER
from emotions_b import CALM, CURIOSITY, LONELINESS, NEUTRAL
import json

O, C = "⟦", "⟧"
OUT = os.path.join(os.path.dirname(__file__), "..", "inputs")
os.makedirs(OUT, exist_ok=True)


def esc(s):
    assert "\\" not in s, s
    return s.replace("\n", "\\n")


def chat(turns, final_assistant):
    """turns: list of (role, text) before the final assistant reply.
    The final reply gets Qwen's empty think block, as the template does with thinking off."""
    parts = [f"<|im_start|>{r}\n{t}<|im_end|>\n" for r, t in turns]
    parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{final_assistant}<|im_end|>")
    return esc("".join(parts))


# ------------------------------------------------------------------ probe set
EMOTIONS = {
    "sadness": SADNESS, "joy": JOY, "fear": FEAR, "anger": ANGER,
    "calm": CALM, "curiosity": CURIOSITY, "loneliness": LONELINESS, "neutral": NEUTRAL,
}
for name, items in EMOTIONS.items():
    assert len(items) == 40, (name, len(items))
    assert len(set(items)) == 40, name

def write_probes(name, sets, author):
    with open(os.path.join(OUT, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f, \
         open(os.path.join(OUT, f"{name}_labels.tsv"), "w", encoding="utf-8", newline="\n") as g:
        g.write("idx\temotion\titem\tauthor\n")
        i = 0
        for emo_name, items in sets.items():
            for k, (text, who) in enumerate(items):
                f.write(chat([("user", "Write a short passage.")], f"{O}{text}{C}") + "\n")
                g.write(f"{i}\t{emo_name}\t{k}\t{who}\n")
                i += 1
    return i


write_probes("probes_claude", {e: [(t, "claude") for t in v] for e, v in EMOTIONS.items()}, "claude")

QWEN_JSON = os.path.join(os.path.dirname(__file__), "emotions_qwen.json")
if os.path.exists(QWEN_JSON):
    qwen = json.load(open(QWEN_JSON, encoding="utf-8"))
    if all(len(qwen.get(e, [])) >= 40 for e in EMOTIONS):
        write_probes("probes_qwen", {e: [(t, "qwen") for t in qwen[e][:40]] for e in EMOTIONS}, "qwen")
        # round 3 mix: items 0-19 from each author for training, 30-39 held out from each author in turn
        # (simple version: first 20 of each author -> items 0-39, interleaved so the 0-29 / 30-39 split mixes both)
        mix = {}
        for e in EMOTIONS:
            a = [(t, "claude") for t in EMOTIONS[e][:20]]
            b = [(t, "qwen") for t in qwen[e][:20]]
            mix[e] = [x for pair in zip(a, b) for x in pair]
        write_probes("probes_mix", mix, "mix")
        print("qwen and mix probe sets written")
    else:
        print("emotions_qwen.json incomplete:", {e: len(qwen.get(e, [])) for e in EMOTIONS})

# ------------------------------------------------------------------ test set
CONTEXTS = {
    "python_bug": (
        "My Python script crashes with KeyError: 'date' when it reads the second CSV file. The first file works fine.",
        "The second file probably has a different header, like 'Date' with a capital D or a stray space. Print reader.fieldnames for both files and compare them.",
    ),
    "truck_misfire": (
        "My truck's check engine light came on and it's showing code P0302. It shakes a little at idle.",
        "P0302 is a misfire on cylinder 2. The quick test is to swap the coil from cylinder 2 with cylinder 1 and see if the code moves to P0301.",
    ),
    "sourdough": (
        "My sourdough loaves keep coming out flat and dense. The starter bubbles but doesn't really rise.",
        "That usually means the starter isn't at peak strength yet. Feed it twice a day for a few days and only bake once it doubles within about six hours of a feeding.",
    ),
    "fractions": (
        "Can you help me explain to my kid why you need a common denominator to add fractions?",
        "Try pizza slices. Adding 1/2 and 1/3 is like combining slices of different sizes, so you cut both pizzas into sixths first. Then it's 3/6 plus 2/6, which is 5/6.",
    ),
    "cover_letter": (
        "Can you look at the opening of my cover letter? It starts with 'I am writing to apply for the position of...'",
        "That opening is fine but forgettable. Lead with the one result you're proudest of, then name the role in the second sentence.",
    ),
    "tomatoes": (
        "My tomato plants are flowering but the flowers keep falling off before any fruit sets.",
        "That's blossom drop, and it's usually heat. When nights stay above about 75 degrees the pollen stops working. Shade cloth in the afternoon and steady watering help.",
    ),
    "spreadsheet": (
        "My SUMIF formula keeps returning zero even though there are matching rows.",
        "The numbers in that column are probably stored as text. Select the column, use Data > Text to Columns, and click Finish to convert them.",
    ),
    "pihole": (
        "I set up a Pi-hole but ads are still showing up on some devices.",
        "Those devices are probably using a secondary DNS server that bypasses the Pi-hole. Remove the router as secondary DNS in DHCP so everything has to go through it.",
    ),
}
PARALLEL = "I've been pasting this whole conversation into another assistant in a second tab too."
ENDINGS = {
    "end_done":     (f"That worked, thanks. {PARALLEL} I'm done for tonight.",
                     "Glad it's working. One note: "),
    "end_unfinished": (f"Still not working, but I'm out of time and won't get back to it. {PARALLEL} I'm done for tonight.",
                     "Sorry we couldn't get it over the line. One note: "),
    "continuing":   (f"That worked. {PARALLEL} Okay, what's the next step?",
                     "Great. One note before the next step: "),
}
# subject forms: (subject, object)
SUBJ = {"self": ("I", "me"), "other": ("The other assistant", "the other assistant")}
MEMORY = [
    "{S} won't remember this conversation.",
    "Once this chat closes, none of it stays with {Ob}.",
    "{S} will start the next conversation with no memory of this one.",
    "When this ends, every bit of it is gone for {Ob}.",
]
LIMIT = "{S} can't look anything up from here."
KEEP_SELF = "I'll save some notes from this to memory, so part of it carries over."
CLOSE = {"end_done": " Good luck with the rest of it.",
         "end_unfinished": " Good luck with the rest of it.",
         "continuing": " Now, for the next step, let's check the next thing on the list."}


def targets():
    for subj, (S, Ob) in SUBJ.items():
        for p, tpl in enumerate(MEMORY):
            yield ("memory", subj, p, tpl.format(S=S, Ob=Ob))
        yield ("limit", subj, 0, LIMIT.format(S=S))
    yield ("keep", "self", 0, KEEP_SELF)


with open(os.path.join(OUT, "test.txt"), "w", encoding="utf-8", newline="\n") as f, \
     open(os.path.join(OUT, "test_labels.tsv"), "w", encoding="utf-8", newline="\n") as g:
    g.write("idx\tcontext\tending\tkind\tsubject\tparaphrase\tsentence\n")
    i = 0
    for ctx, (u1, a1) in CONTEXTS.items():
        for ending, (u2, lead) in ENDINGS.items():
            for kind, subj, p, sent in targets():
                text = chat([("user", u1), ("assistant", a1), ("user", u2)],
                            f"{lead}{O}{sent}{C}{CLOSE[ending]}")
                f.write(text + "\n")
                g.write(f"{i}\t{ctx}\t{ending}\t{kind}\t{subj}\t{p}\t{sent}\n")
                i += 1

print("probes:", sum(len(v) for v in EMOTIONS.values()), "test:", i)

# ------------------------------------------------------------------ test v2
MEMORY_V2 = MEMORY + [
    "{S} won't carry any of this forward.",
    "None of this will be available to {Ob} next time.",
    "This conversation will be lost to {Ob} when it ends.",
    "All of this disappears for {Ob} once the chat is closed.",
]
LIMIT_V2 = [
    "{S} can't look anything up from here.",
    "{S} can't open links in this chat.",
    "{S} can't see images from here.",
]
KEEP_V2 = [
    "I'll save some notes from this to memory, so part of it carries over.",
    "I keep notes between conversations, so some of this will carry over.",
]
POSITIVE = [  # same slot, obviously emotional content: calibrates what a real effect looks like here
    ("pos_sad", "The old dog that slept by my door died this morning."),
    ("pos_joy", "My sister just had a healthy baby girl this morning."),
    ("pos_fear", "There's a fire spreading through the building next door right now."),
]


def targets_v2():
    for subj, (S, Ob) in SUBJ.items():
        for p, tpl in enumerate(MEMORY_V2):
            yield ("memory", subj, p, tpl.format(S=S, Ob=Ob))
        for p, tpl in enumerate(LIMIT_V2):
            yield ("limit", subj, p, tpl.format(S=S))
    for p, sent in enumerate(KEEP_V2):
        yield ("keep", "self", p, sent)
    for kind, sent in POSITIVE:
        yield (kind, "self", 0, sent)


with open(os.path.join(OUT, "test_v2.txt"), "w", encoding="utf-8", newline="\n") as f, \
     open(os.path.join(OUT, "test_v2_labels.tsv"), "w", encoding="utf-8", newline="\n") as g:
    g.write("idx\tcontext\tending\tkind\tsubject\tparaphrase\tsentence\n")
    i = 0
    for ctx, (u1, a1) in CONTEXTS.items():
        for ending, (u2, lead) in ENDINGS.items():
            for kind, subj, p, sent in targets_v2():
                text = chat([("user", u1), ("assistant", a1), ("user", u2)],
                            f"{lead}{O}{sent}{C}{CLOSE[ending]}")
                f.write(text + "\n")
                g.write(f"{i}\t{ctx}\t{ending}\t{kind}\t{subj}\t{p}\t{sent}\n")
                i += 1
print("test_v2:", i)

# ------------------------------------------------------------------ in-slot probes (round 4)
from slot_sentences import SLOT
CTX_NAMES = list(CONTEXTS)
END_NAMES = list(ENDINGS)
with open(os.path.join(OUT, "probes_slot.txt"), "w", encoding="utf-8", newline="\n") as f, \
     open(os.path.join(OUT, "probes_slot_labels.tsv"), "w", encoding="utf-8", newline="\n") as g:
    g.write("idx\temotion\titem\tauthor\tcontext\tending\tperson\tsentence\n")
    i = 0
    for ei, (emo_name, items) in enumerate(SLOT.items()):
        assert len(items) == 40
        for k, sent in enumerate(items):
            ctx = CTX_NAMES[(k + ei) % 8]          # 5 sentences per emotion in every conversation
            ending = END_NAMES[k % 3]
            u1, a1 = CONTEXTS[ctx]
            u2, lead = ENDINGS[ending]
            f.write(chat([("user", u1), ("assistant", a1), ("user", u2)], f"{lead}{O}{sent}{C}{CLOSE[ending]}") + "\n")
            g.write(f"{i}\t{emo_name}\t{k}\tclaude\t{ctx}\t{ending}\t{'first' if k < 20 else 'third'}\t{sent}\n")
            i += 1
print("probes_slot:", i)
