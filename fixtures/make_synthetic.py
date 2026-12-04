#!/usr/bin/env python3
"""
Generate the SYNTHETIC fixture lectures used by the tests and the smoke-test
evaluation.

These are hand-written transcripts, not real recordings. Timestamps are
artificial (one sentence every 10 seconds). Their only purpose is to give the
pipeline deterministic input with known structure:

  - a prerequisite (what a resource is) taught well before the main concept
  - a definition, the four conditions, a worked example
  - a near-duplicate recap of the definition (tests redundancy removal)
  - a second, unrelated lecture (tests multi-lecture handling and filtering)

NEVER report numbers computed on this fixture as research results.

    python3 fixtures/make_synthetic.py            # writes fixtures/synthetic/
"""

import json
from pathlib import Path

DEADLOCK = [
    # 0-40s: intro
    "Welcome back everyone, today we are going to talk about deadlocks in operating systems.",
    "Before we get to deadlocks we need to be clear about some basic vocabulary.",
    "This topic usually appears in the midterm exam so please pay attention.",
    "Let me first recall how processes interact with the system.",
    # 40-110s: prerequisite - resources
    "A resource is anything a process needs in order to make progress, such as a printer, a file, or a memory block.",
    "Resources come in types, and each resource type can have several identical instances.",
    "A process uses a resource in three steps: request the resource, use the resource, and release the resource.",
    "If the resource is not available when requested, the requesting process must wait.",
    "Some resources are non-sharable, which means only one process can use them at a time.",
    "Keep this request, use, release cycle in mind, because everything today builds on it.",
    "Now we are ready for the main topic.",
    # 110-170s: definition of deadlock
    "A deadlock is a situation where a set of processes are blocked forever, each waiting for a resource held by another process in the set.",
    "None of the waiting processes can ever proceed, because the resource it needs will never be released.",
    "So deadlock is not slowness, it is a permanent wait with no progress at all.",
    "The operating system cannot resolve it unless it intervenes from outside.",
    "This is different from a process that is merely slow or busy.",
    "Let us now see when deadlock can happen.",
    # 170-230s: four conditions
    "Deadlock can arise only if four conditions hold simultaneously.",
    "The first condition is mutual exclusion: at least one resource must be non-sharable.",
    "The second condition is hold and wait: a process holds at least one resource while waiting to acquire additional resources.",
    "The third condition is no preemption: a resource can be released only voluntarily by the process holding it.",
    "The fourth condition is circular wait: there is a cycle of processes, each waiting for a resource held by the next process in the cycle.",
    "All four conditions are necessary, so breaking any single one prevents deadlock.",
    # 230-280s: example
    "For example, consider two processes P1 and P2 and two resources, a printer and a scanner.",
    "P1 holds the printer and requests the scanner, while P2 holds the scanner and requests the printer.",
    "Each process waits for the other, so we have circular wait, and both processes are deadlocked.",
    "Notice that all four conditions are visible in this small printer and scanner example.",
    "Neither process will release what it holds, so they wait forever.",
    # 280-330s: near-duplicate recap of the definition
    "To repeat, a deadlock is a situation where a set of processes are blocked forever, each waiting for a resource held by another process in the set.",
    "None of the waiting processes can ever proceed, because the resource it needs is never released.",
    "So again, deadlock is a permanent wait with no progress at all.",
    "Make sure you can write this definition in the exam.",
    "Now let us move to how we can avoid it.",
    # 330-400s: banker's algorithm
    "The banker's algorithm is a deadlock avoidance algorithm proposed by Dijkstra.",
    "Each process must declare in advance the maximum number of instances of each resource type it may need.",
    "A state is called safe if there exists a sequence in which every process can finish with the available resources.",
    "The banker's algorithm grants a request only if the resulting state is still safe.",
    "If granting the request would lead to an unsafe state, the process must wait.",
    "An unsafe state is not necessarily a deadlock, but it may lead to one.",
    "The algorithm uses the available vector, the max matrix, the allocation matrix and the need matrix.",
    # 400-440s: starvation
    "Students often confuse deadlock with starvation.",
    "Starvation means a process waits indefinitely because other processes keep getting the resource first.",
    "Unlike deadlock, in starvation the system as a whole is still making progress.",
    "Aging is a common technique to prevent starvation.",
    # 440-470s: summary
    "To summarise, we defined resources, deadlock, the four necessary conditions and the banker's algorithm.",
    "Next class we will study deadlock detection and recovery.",
    "Thank you.",
]

PAGING = [
    "Today's lecture is about paging in memory management.",
    "Paging divides physical memory into fixed size blocks called frames.",
    "Logical memory is divided into blocks of the same size called pages.",
    "The page table maps each page number to a frame number.",
    "A logical address is split into a page number and a page offset.",
    "Paging avoids external fragmentation, but it can cause internal fragmentation.",
    "The translation lookaside buffer is a small fast cache of page table entries.",
    "A TLB hit avoids an extra memory access for the page table.",
    "The effective access time depends on the TLB hit ratio.",
    "That is all for paging today.",
]

# slide windows (seconds): synthetic stand-ins for stage2 output
DEADLOCK_SLIDES = [(0, 40), (40, 110), (110, 170), (170, 230), (230, 280),
                   (280, 330), (330, 400), (400, 440), (440, 470)]
PAGING_SLIDES = [(0, 30), (30, 70), (70, 100)]

QUESTIONS = [
    {"id": "s01", "question": "What is a deadlock?", "type": "factual",
     "video_id": "synthetic_os_deadlock", "gold_start": 110, "gold_end": 150},
    {"id": "s02", "question": "What are the four necessary conditions for deadlock?",
     "type": "factual", "video_id": "synthetic_os_deadlock", "gold_start": 170, "gold_end": 230},
    {"id": "s03", "question": "Explain circular wait with an example.", "type": "multihop",
     "video_id": "synthetic_os_deadlock",
     "gold_spans": [[210, 220], [230, 260]]},
    {"id": "s04", "question": "How does the banker's algorithm decide whether to grant a request?",
     "type": "factual", "video_id": "synthetic_os_deadlock", "gold_start": 330, "gold_end": 390},
    {"id": "s05", "question": "What is a safe state?", "type": "factual",
     "video_id": "synthetic_os_deadlock", "gold_start": 350, "gold_end": 360},
    {"id": "s06", "question": "What is the difference between deadlock and starvation?",
     "type": "multihop", "video_id": "synthetic_os_deadlock",
     "gold_spans": [[110, 150], [400, 430]]},
    {"id": "s07", "question": "What steps does a process follow to use a resource, and why does that matter for deadlock?",
     "type": "multihop", "video_id": "synthetic_os_deadlock",
     "gold_spans": [[60, 70], [110, 130]]},
    {"id": "s08", "question": "What does the page table do?", "type": "factual",
     "video_id": "synthetic_os_paging", "gold_start": 30, "gold_end": 40},
    {"id": "s09", "question": "What is a TLB hit?", "type": "factual",
     "video_id": "synthetic_os_paging", "gold_start": 60, "gold_end": 90},
    {"id": "s10", "question": "How does the round robin CPU scheduler choose a time quantum?",
     "type": "absent", "video_id": "synthetic_os_deadlock", "gold_start": None, "gold_end": None},
    {"id": "s11", "question": "Who invented the TCP congestion control algorithm?",
     "type": "absent", "video_id": "synthetic_os_paging", "gold_start": None, "gold_end": None},
]


def transcript(video_id, lines, step=10.0):
    return {"video": f"synthetic://{video_id}", "video_id": video_id,
            "model": "synthetic (hand-written test fixture)",
            "segments": [{"id": i, "start": i * step, "end": i * step + step - 0.5,
                          "text": t} for i, t in enumerate(lines)]}


def slides(video_id, windows):
    return {"video": f"synthetic://{video_id}", "video_id": video_id,
            "duration": windows[-1][1], "params": {"synthetic": True},
            "slides": [{"slide_id": i, "t_start": float(a), "t_end": float(b),
                        "duration": float(b - a), "timestamp": float(a),
                        "image": f"slides/slide_{i:03d}.jpg",
                        "source_video_id": video_id,
                        "slide_key": f"{video_id}__slide_{i:03d}"}
                       for i, (a, b) in enumerate(windows)]}


def write(root: Path):
    for vid, lines, wins, url in [
        ("synthetic_os_deadlock", DEADLOCK, DEADLOCK_SLIDES,
         "https://www.youtube.com/watch?v=AAAAAAAAAAA"),
        ("synthetic_os_paging", PAGING, PAGING_SLIDES, None),
    ]:
        d = root / "data" / vid
        d.mkdir(parents=True, exist_ok=True)
        (d / "transcript.json").write_text(json.dumps(transcript(vid, lines), indent=2))
        (d / "slides.json").write_text(json.dumps(slides(vid, wins), indent=2))
        src = {"video_id": vid, "title": vid.replace("_", " "), "url": url,
               "source": "synthetic fixture"}
        (d / "source.json").write_text(json.dumps(src, indent=2))
    (root / "questions.json").write_text(json.dumps(
        {"_readme": ["SYNTHETIC smoke-test questions for the synthetic fixture lectures.",
                     "Not a benchmark. Do not report these numbers as results."],
         "questions": QUESTIONS}, indent=2))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "synthetic"
    write(out)
    print(f"wrote {out}")
