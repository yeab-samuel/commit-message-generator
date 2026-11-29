"""The decisions the Project 2 bandit chooses between ("arms").

An arm is one way of producing a commit message for a diff: which prompt,
whether the LoRA adapter is on, and how the text is decoded. Every arm is
generated for every request once (src/generate_arms.py, on a GPU), so the
bandit can later be trained and tested on the saved outputs without a GPU
("offline evaluation").

`cost` is a rough compute cost in "greedy generations" and is only used by the
reward (src/reward.py). The baseline needs no model, so it is free.
"""
from dataclasses import dataclass, field

from .prompt import INSTRUCTION

# Prompt from the Project 1 notebook (prompt experiments on the dev set).
SHORT_INSTRUCTION = (
    "Write a git commit message for this code change: one short line, "
    "at most 10 words, starting with a verb like Fix, Add, Remove, Rename or Update. "
    "Describe what the change does, not what the code is about. "
    "Reply with only the message.\n\n"
)

CONVENTIONAL_INSTRUCTION = (
    "Write a Conventional Commit message for this code change, in the form "
    "'type: short description', where type is one of fix, feat, refactor, docs, test or chore. "
    "One line only. Reply with only the message.\n\n"
)


@dataclass(frozen=True)
class Arm:
    name: str
    use_model: bool = True
    adapter: bool = True
    instruction: str = INSTRUCTION
    gen_kwargs: dict = field(default_factory=lambda: {"do_sample": False})
    cost: float = 1.0
    description: str = ""


ARMS = {
    a.name: a
    for a in [
        Arm("baseline", use_model=False, adapter=False, cost=0.0,
            description="'Update <file>' rule, no model"),
        Arm("v1_greedy", description="fine-tuned v1, trained prompt, greedy (the Project 1 model)"),
        Arm("prompted_greedy", adapter=False,
            description="base model, trained prompt, greedy (Project 1 'prompted only')"),
        Arm("v1_short", instruction=SHORT_INSTRUCTION,
            description="fine-tuned v1 with the short-message prompt"),
        Arm("v1_beam4", gen_kwargs={"do_sample": False, "num_beams": 4}, cost=2.0,
            description="fine-tuned v1, beam search (4 beams)"),
        Arm("v1_sample", gen_kwargs={"do_sample": True, "temperature": 0.7, "top_p": 0.9},
            description="fine-tuned v1, sampled at temperature 0.7 (seeded)"),
        Arm("prompted_conv", adapter=False, instruction=CONVENTIONAL_INSTRUCTION,
            description="base model asked for a Conventional Commit message"),
    ]
}

ARM_NAMES = list(ARMS)
MODEL_ARMS = [n for n, a in ARMS.items() if a.use_model]
