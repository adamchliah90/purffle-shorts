"""AI scriptwriting: one LLM call returns the whole Short — hook, scenes with per-scene footage
queries, title, description, hashtags and tags — so everything describes the same video.

A second call, the Script Doctor, scores the draft for retention and rewrites what is weak. Scripts can
also be translated for multi-language channels, and two-speaker formats (dialogue, chat) carry a
speaker per scene so each line gets its own voice."""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .config import Settings
from .utils import clean_narration, emphasis_key, strip_emoji, truncate_words

log = logging.getLogger("purffle")

LANGUAGES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
    "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "mr": "Marathi", "ur": "Urdu",
    "ar": "Arabic", "ru": "Russian", "ja": "Japanese", "ko": "Korean", "zh": "Chinese (Mandarin)",
    "id": "Indonesian", "tr": "Turkish", "nl": "Dutch", "pl": "Polish", "vi": "Vietnamese", "th": "Thai",
    "fil": "Filipino", "uk": "Ukrainian", "sv": "Swedish",
}

STYLES = {
    "facts": "Rapid-fire surprising facts about one specific subject, each one more surprising than the last.",
    "story": "A tight true story: a hook that opens a loop, rising tension, then a satisfying twist or payoff.",
    "listicle": "A top-3 countdown (number 3, number 2, number 1) where number 1 is the most surprising.",
    "myth": "Myth vs. fact: state a belief most people hold, then bust it with clear evidence.",
    "quiz": "Open with a question the viewer will try to answer, build suspense, reveal the answer at the end.",
    "motivational": "A punchy real-life micro-story or principle that ends with a memorable one-line takeaway.",
    "news": "Explain a current story neutrally: what happened, why it matters, what happens next.",
    "explainer": "Explain one idea so a 12-year-old gets it, using one vivid analogy.",
    "dialogue": "A fast back-and-forth between two people, A and B. A is curious or skeptical and asks; B "
                "answers with surprising, specific facts. The last line is a punchline.",
    "chat": "A text-message conversation between A and B that tells a gripping story in real time, with "
            "a twist near the end. Written exactly like real texts: short, casual, emotional.",
    "reddit": "A believable first-person Reddit-style story about a recognisable human conflict, with "
              "a strong hook, connected escalation and a meaningful dilemma or earned payoff.",
}
MULTI_SPEAKER = {"dialogue", "chat"}
CARD_STYLES = {"reddit"}                  # single narrator, with an explicit fictional-story card
AUTO_STYLES = ["facts", "facts", "story", "story", "listicle", "myth", "quiz", "explainer"]
DEFAULT_CAST = {"dialogue": ["Alex", "Sam"], "chat": ["Unknown", "Me"], "reddit": ["Relato ficticio", "Narrador"]}

# YouTube video category ids
CATEGORIES = {
    "education": "27", "science": "28", "entertainment": "24", "people": "22", "howto": "26",
    "news": "25", "gaming": "20", "autos": "2", "sports": "17", "travel": "19", "comedy": "23",
    "film": "1", "music": "10", "pets": "15",
}

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "speaker": {"type": "string", "enum": ["A", "B"]},
        "narration": {"type": "string"},
        "search_query": {"type": "string"},
        "image_prompt": {"type": "string"},
        "emphasis": {"type": "array", "items": {"type": "string"}},
        "emoji": {"type": "string"},
    },
    "required": ["speaker", "narration", "search_query", "image_prompt", "emphasis", "emoji"],
    "additionalProperties": False,
}

SCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "topic": {"type": "string"},
        "title": {"type": "string"},
        "hook_text": {"type": "string"},
        "cast": {"type": "array", "items": {"type": "string"}},
        "scenes": {"type": "array", "items": SCENE_SCHEMA},
        "description": {"type": "string"},
        "hashtags": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "category": {"type": "string", "enum": list(CATEGORIES)},
    },
    "required": ["topic", "title", "hook_text", "cast", "scenes", "description", "hashtags", "tags", "category"],
    "additionalProperties": False,
}

# The Script Doctor grades eight things separately (0-10 each); the retention score is their weighted sum.
# Separate, concrete questions give steadier and more explainable scores than one overall number.
RUBRIC = {
    "hook": (0.20, "the opening is immediately compelling and honestly represents the story"),
    "curiosity": (0.10, "the viewer has a clear reason to keep watching without fake mystery bait"),
    "pacing": (0.15, "every beat advances the story; no padding, repetition or rushed leaps"),
    "specificity": (0.05, "only useful concrete details; no decorative names, dates or objects"),
    "payoff": (0.10, "the ending delivers on the opening and leaves a meaningful consequence or dilemma"),
    "accuracy": (0.05, "events and details are plausible; factual claims are not invented"),
    "originality": (0.10, "the premise, conflict mechanism, progression and ending feel distinct rather than recycled"),
    "coherence": (0.15, "title, hook, scenes and ending describe one consistent story with clear cause and effect"),
    "closure": (0.10, "important objects, clues, promises and questions are resolved or deliberately explained; no abandoned setup"),
}
RUBRIC_SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "integer"} for k in RUBRIC},
    "required": list(RUBRIC),
    "additionalProperties": False,
}
REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "rubric": RUBRIC_SCHEMA,
        "issues": {"type": "array", "items": {"type": "string"}},
        "script": SCRIPT_SCHEMA,
    },
    "required": ["rubric", "issues", "script"],
    "additionalProperties": False,
}
SCORE_SCHEMA = {
    "type": "object",
    "properties": {"rubric": RUBRIC_SCHEMA, "issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["rubric", "issues"],
    "additionalProperties": False,
}
REVIEW_TEMPERATURE = 0.2  # grading should be repeatable; writing stays creative

WORDS_PER_SECOND = 2.6


@dataclass
class Scene:
    narration: str
    search_query: str
    image_prompt: str = ""
    speaker: str = "A"
    emphasis: list[str] = field(default_factory=list)  # words of the narration highlighted on screen
    emoji: str = ""                                    # one emoji popped in above the captions


@dataclass
class Script:
    topic: str
    title: str
    hook_text: str
    scenes: list[Scene]
    description: str
    hashtags: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    category: str = "education"
    style: str = "facts"
    language: str = "en"
    cast: list[str] = field(default_factory=list)
    score: int | None = None           # Script Doctor retention score (0-100) of this exact script
    review: list[str] = field(default_factory=list)  # what the Script Doctor found
    rubric: dict[str, int] = field(default_factory=dict)  # the sub-scores behind ``score`` (0-10 each)

    @property
    def narration(self) -> str:
        return " ".join(s.narration for s in self.scenes)

    @property
    def category_id(self) -> str:
        return CATEGORIES.get(self.category, "27")

    @property
    def multi_speaker(self) -> bool:
        return any(s.speaker == "B" for s in self.scenes)

    def speaker_name(self, speaker: str) -> str:
        i = 1 if speaker == "B" else 0
        return self.cast[i] if i < len(self.cast) else speaker

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Script:
        known = {f.name for f in fields(cls)}
        scene_keys = {f.name for f in fields(Scene)}
        d = {k: v for k, v in dict(d).items() if k in known}
        d["scenes"] = [Scene(**{k: v for k, v in s.items() if k in scene_keys}) for s in d.get("scenes", [])]
        return cls(**d)


def pick_style(settings: Settings, source: str) -> str:
    if settings.style in STYLES:
        return settings.style
    if source == "trending":
        return "news"
    if source in ("wikipedia", "reddit", "rss"):
        return "story"
    return random.choice(AUTO_STYLES)


def scene_plan(style: str, target_seconds: int) -> tuple[int, int]:
    """(words, scenes) for a target length. Chat messages are short, so a chat has more of them."""
    words = int(target_seconds * WORDS_PER_SECOND)
    if style == "chat":
        return words, max(6, min(18, round(target_seconds / 2.8)))
    if style == "dialogue":
        return words, max(6, min(14, round(target_seconds / 3.5)))
    if style == "reddit":
        return words, max(5, min(12, round(target_seconds / 4.5)))
    return words, max(4, min(10, round(target_seconds / 5.5)))


def _format_rules(style: str) -> str:
    if style == "dialogue":
        return ("- Each scene is ONE line spoken by ONE person. Alternate speakers: A, B, A, B...\n"
                "- cast: two short first names, [name of A, name of B]. Nobody says their own name.\n")
    if style == "chat":
        return ("- Each scene is ONE text message (max 18 words) from A or B. Messages may be 1-3 words. "
                "Consecutive messages from the same person are fine.\n"
                "- cast: [contact name shown at the top of the chat (e.g. Mom, Unknown Number, Jake), \"Me\"]. "
                "B is \"Me\", the phone's owner.\n"
                "- No emojis. The story must be fiction that is clearly plausible, never about real people.\n")
    if style == "reddit":
        return ("- speaker is always \"A\": the poster, telling it in the first person.\n"
                "- Scene 1 narration is ONLY the post title: a first-person question or confession, max 16 words. "
                "Spell things out for the voice (\"Am I wrong for\", not \"AITA\"; no abbreviations like TIFU).\n"
                "- cast: [Relato ficticio, Narrador]. Never invent a subreddit, username or claim that a real Reddit user posted it. hook_text is not shown for this format.\n"
                "- Fiction written in a Reddit-inspired first-person style, clearly labelled as fiction. Never invent a real-looking subreddit or username. No emojis.\n"
                "- The story must be plausible everyday drama, not an absurd stunt. Build to a meaningful choice, consequence or earned revelation; never force a twist.\n")
    return "- speaker is always \"A\" (one narrator). cast: [\"Narrator\"].\n"


def build_prompt(subject: str, style: str, settings: Settings, avoid: list[str], context: str = "",
                 insights: str = "", keywords: str = "") -> tuple[str, str]:
    lang = LANGUAGES.get(settings.language, settings.language)
    words, n_scenes = scene_plan(style, settings.target_seconds)
    ending_rule = (
        "- End on a difficult, specific question or unresolved moral dilemma. Do NOT add a generic follow/subscribe CTA.\n"
        if style == "reddit" else
        "- End with a short, natural call to action (max 8 words), only if it fits the format.\n"
    )
    system = (
        "You are a senior short-form storyteller and an exceptionally demanding realism editor. "
        "Your first priority is a believable, emotionally engaging story; virality comes from human stakes, "
        "not random shock. Write natural Spanish from Spain when the requested language is Spanish.\n\n"
        "REALISM RULES — NON-NEGOTIABLE:\n"
        "- Build stories around recognisable human conflicts: trust, friendship, family, relationships, "
        "work, school, neighbours, money, boundaries, jealousy, responsibility or misunderstandings.\n"
        "- Every important action must have a clear, believable motivation and consequence. The plot must "
        "work as a chain of cause and effect, not a pile of unrelated incidents.\n"
        "- Keep the premise grounded in ordinary life. Use plausible details and proportionate reactions.\n"
        "- A character cannot be a convincing antagonist merely because the story labels them mean, evil or jealous. Show a credible motive, mistaken belief, self-interest, prior dispute or specific behaviour; keep uncertainty when the narrator cannot know their motive.\n"
        "- Distinguish evidence carefully: proof that the narrator was away does not automatically prove nobody else had access to the home. Each accusation must be answered by evidence that actually addresses it.\n"
        "- If a character makes a serious accusation, explain what they observed, what they inferred and where that inference could be wrong. Do not treat suspicion as proof.\n"
        "- Do not make an entire neighbourhood, workplace or friend group instantly turn against someone without showing how the rumour spread and why people believe it. Use varied, realistic reactions.\n"
        "- Threats and consequences must be proportionate and plausible. Do not use the police, courts, employers or authorities as magical devices that instantly settle a dispute.\n"        "- No bizarre accidents, arbitrary disasters, cartoonish villains, random objects being destroyed, "
        "implausible coincidences, secret masterminds or twists that come from nowhere.\n"
        "- Do not confuse 'unexpected' with 'absurd'. A strong twist should make earlier details click "
        "into place and feel surprising in hindsight.\n"
        "- Keep the cast as small as the story needs, usually 1–3 relevant people. The narrator needs a clear motive; a secondary character only needs enough motivation to make their actions understandable. Do not invent backstory just to fill space.\n"
        "- Give the narrator something real to lose: a friendship, trust, a job opportunity, money, dignity "
        "or a family relationship. Make the consequences matter.\n"
        "- Avoid generic AI story patterns: 'then everything changed', unexplained secrets, perfect timing, "
        "overdramatic reactions and endings that solve everything instantly.\n"
        "- If a premise sounds like a random comedy sketch or an unbelievable chain of events, discard it "
        "and invent a more credible conflict before writing.\n\n"
        "DIVERSITY RULES — IMPORTANT:\n"
        "- Do not default to the same plot: someone refuses a favour, gets called selfish, and the family or friend group turns against them. Avoid repeating that structure.\n"
        "- Avoid overusing family caregiving, unpaid lifts, borrowed money, jealousy, blocked messages, silent treatment and sudden group rejection. Use them only when the premise genuinely requires them.\n"
        "- Choose a distinct story engine for each premise: a misunderstanding corrected by evidence; a quiet sacrifice discovered late; a fair compromise with an unexpected cost; a workplace credit dispute; a shared-resource problem; a promise that conflicts with a new responsibility; a small mystery with an ordinary explanation; a repair attempt that backfires; a moral trade-off where both sides have valid reasons; or an unintended consequence of a well-meant decision.\n"
        "- Vary the setting, relationships, protagonist role, source of tension, emotional tone, narrative shape and type of ending. Do not rely on the same angry antagonist or the same social punishment.\n"
        "- Across consecutive videos, change at least three of these: opening device, relationship, setting, conflict mechanism, key reveal, emotional tone and ending type. A new title alone does not make a story original.\n"
        "- Give both sides understandable motives where possible. Let the narrator be partly wrong sometimes; not every story needs a villain or a clean victory.\n"
        "- A premise must contain a specific situation, not just a broad label such as family problems or friendship drama. Invent a fresh, plausible situation before drafting.\n"
        "- Reddit-style stories are fictional dramatizations, not posts copied from Reddit. Never invent a subreddit, username, source or real-person attribution. Make the description transparent that the story is fictional.\n\n"
        "RETENTION AND STRUCTURE:\n"
        "- Open with the most intriguing concrete moment, not a vague teaser.\n"
        "- Establish who is involved and what is at stake quickly, without a long introduction.\n"
        "- Escalate through 2–3 connected developments. Each scene must add information, pressure or a choice.\n"
        "- Use one or two concrete details only where they make the situation clearer or more memorable; do not force names, numbers, dates or backstory into every story.\n"
        "- Keep the central question alive until the ending. Pay off the opening; do not bolt on a random twist.\n"
        "- In Reddit mode, scene 1 narration must be exactly the title, with normal sentence punctuation; the on-screen hook_text is separate.\n"
        "- Every important object, clue, promise or question introduced must matter later or be explicitly dismissed; never introduce coordinates, letters, secrets or evidence and then abandon them.\n"
        "- The ending must explain what the discovery changes and why the narrator or another character reacts that way. Avoid instant emotional resolutions without a believable conversation or action.\n"
        "- The title, first scene and rest of the story must refer to the same central situation. If the title promises an online partnership, explain that partnership plainly; do not make it sound like an unrelated chain takeover.\n"
        "- Prefer clear everyday wording over dramatic or literary phrases that a real person would not naturally say aloud.\n"
        "- Write for spoken narration: concise sentences, varied rhythm and natural punctuation.\n\n"
        "REDDIT STORY MODE:\n"
        "Write like a believable first-person post someone might genuinely share online. It is fictional, "
        "but must feel like an ordinary person's account, not a screenplay or a made-up viral stunt. "
        "Use natural Spain Spanish, contractions and everyday phrasing where appropriate. "
        "The narrator may be imperfect or mistaken; avoid making them automatically the hero. "
        "Create a real dilemma where reasonable viewers could disagree. End with the dilemma or question, "
        "not a generic request to follow or subscribe.\n\n"
        "FINAL QUALITY GATE:\n"
        "Before returning, silently check: could this plausibly happen? Does every event follow from the "
        "previous one? Are the characters' motives clear? Is the conflict emotionally understandable? "
        "Does the ending pay off the setup? If any answer is no, rewrite the story. Prefer a simple, "
        "credible and gripping story over an elaborate but ridiculous one.\n\n"
        "Follow the requested format and JSON schema exactly. Return one valid JSON object and nothing else."
    )
    avoid_block = ""
    if avoid:
        avoid_block = "Do NOT repeat any of these recent videos:\n" + "\n".join(f"- {a}" for a in avoid[:40]) + "\n\n"
    ctx = f"Background information (use it, don't invent beyond it):\n{context.strip()}\n\n" if context else ""
    ins = f"{insights.strip()}\n\n" if insights else ""
    ins += f"{keywords.strip()}\n\n" if keywords else ""
    user = f"""Write one YouTube Short.

Subject: {subject}
If the subject is broad, choose ONE specific, surprising, lesser-known topic inside it.
Format: {STYLES[style]}
Audience: {settings.audience}
Language: {lang} for narration, title, hook_text, cast and description. search_query and image_prompt are ALWAYS English.

{ctx}{ins}{avoid_block}Rules:
- Total narration about {words} words (~{settings.target_seconds} seconds spoken), split into about {n_scenes} scenes.
{_format_rules(style)}- Scene 1 is the hook: a bold claim or question that stops the scroll in under 2 seconds. Never "In this video", never a greeting.
- For fictional Reddit stories, plausibility is mandatory: choose one ordinary human conflict, give every character a clear motive, and make each event cause the next.
- Do not excuse weak character writing with "they are just a bad person". Show observable actions and a believable reason, or admit the motive is unknown from the narrator's perspective.
- Check whether each piece of evidence proves the exact claim being disputed; do not let an unrelated receipt, ticket or alibi magically settle a different allegation.
- Give accusations a clear origin, show how the narrator responds, and make later reactions follow from what each character knows.
- Keep the story specific but believable. No random disasters, bizarre accidents, cartoonish behaviour, absurd coincidences, arbitrary destruction or twist unrelated to the setup.
- Prefer conflicts about friendship, family, relationships, work, school, neighbours, money, trust or personal boundaries. Make the stakes emotionally meaningful.
- Avoid the overused pattern of refusing a favour, being called selfish, and then being ignored by everyone. Do not reuse the same conflict mechanism from recent videos.
- Vary the kind of story: not every video should be an argument. Some can centre on a discovery, a misunderstanding, a difficult compromise, a quiet act of kindness, a practical problem or an unintended consequence.
- Make the narrator and other characters feel distinct. Give both sides credible motives; sometimes the narrator should have made a mistake too.
- For fictional Reddit-style stories, the description must clearly say the story is fictional. Never use tags such as "historia real", "caso real" or wording that implies a verified true account.
- Use only as many characters as the story needs, usually 1–3. Give the narrator a clear motive; secondary characters need only enough context to make their actions understandable.
- Show what the narrator wants, what changes, and why the outcome matters. Keep the chain of events easy to follow in one listen.
- Keep title, opening and narration consistent. If a title mentions a collaboration, partnership or online sales arrangement, explain what it actually means in plain language.
- The ending must follow from the story and leave a real decision, consequence or dilemma. Never add a twist just for shock.
- Use a few concrete details when useful, not a pile of names, numbers and dates. Every line earns its place; do not pad a quick story.
{ending_rule.strip()}
- PUNCTUATION AND VOICE: Write natural spoken Spanish. End every scene with correct sentence punctuation so the voice gets a brief, natural reset between story beats. Use full stops for completed thoughts and commas only where Spanish grammar calls for them. Do not insert commas just to manufacture breaths. Never use ellipses (...), repeated dots, dramatic dashes, semicolons or colon pauses; they create awkward or overlong TTS silences. Avoid fragments that sound like separate announcements. The final line must use a question mark if it is a question.
- Narration is spoken by a voice: no emojis, hashtags, labels, brackets or stage directions.
- search_query: 1-4 English words describing concrete, filmable stock footage for that scene (e.g. "octopus underwater", "old library books"). No abstract words.
- image_prompt: one vivid English sentence for an AI image of that scene, no text or letters in the image.
- emphasis: the 1-2 words of that scene's narration that carry it (a number, a name, the surprising word), copied exactly as written there. They are highlighted on screen; use [] when nothing stands out.
- emoji: ONE emoji that fits that scene, popped up on screen above the captions (e.g. 🐙 for an octopus, 🤯 for a twist), or "" when none fits. Never put emoji in the narration.
- title: max 60 characters, curiosity-driven but honest, no hashtags, no quotes.
- hook_text: max 6 words shown on screen during the first seconds.
- description: 2-3 sentences plus one question that invites comments. No hashtags.
- hashtags: 3-5 relevant hashtags. tags: 8-15 search keywords.
- category: one of {", ".join(CATEGORIES)}.

Return JSON with keys: topic, title, hook_text, cast, scenes (array of {{speaker, narration, search_query, image_prompt, emphasis, emoji}}), description, hashtags, tags, category."""
    return system, user


def _clean_tag(tag: str) -> str:
    return re.sub(r"[<>\"#]", "", strip_emoji(str(tag))).strip()


def _clean_hashtag(tag: str) -> str:
    t = re.sub(r"[^\w]", "", strip_emoji(str(tag)), flags=re.UNICODE)
    return f"#{t}" if t else ""


def _speaker(value) -> str:
    return "B" if str(value or "A").strip().upper().startswith("B") else "A"


def _handle(name: str, prefix: str) -> str:
    """'confessions' -> 'r/confessions'; spaces become underscores, as in real handles."""
    core = re.sub(r"^/?[ru]/", "", name.strip(), flags=re.I)
    core = re.sub(r"\s+", "_", core).strip("_/") or "anonymous"
    return prefix + core[:22]


_KEY_WORD = re.compile(r"\w", re.UNICODE)
_STOP = {"the", "and", "but", "for", "with", "that", "this", "was", "are", "you", "your", "its", "his", "her",
         "they", "them", "their", "from", "have", "has", "had", "not", "all", "can", "will", "just", "into"}


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF]")


def one_emoji(value) -> str:
    """The first emoji in ``value`` (with its variation selector, skin tone or zero-width-joined parts),
    or "" when there is none."""
    text = str(value or "").strip()
    m = _EMOJI.search(text)
    if not m:
        return ""
    out, i = m.group(), m.end()
    while i < len(text) and (text[i] in "\ufe0f\u200d" or "\U0001F3FB" <= text[i] <= "\U0001F3FF"
                             or (text[i - 1] == "\u200d" and _EMOJI.match(text[i]))):
        out += text[i]
        i += 1
    return out.rstrip("\u200d")


def _emphasis(value, narration: str, limit: int = 3) -> list[str]:
    """The LLM's emphasis words that really occur in the narration (so they can be found when the line is
    spoken), split into single words, without common little words."""
    spoken = {emphasis_key(w) for w in narration.split()}
    out: list[str] = []
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    for item in items:
        for w in str(item).split():
            k = emphasis_key(w)
            if k and _KEY_WORD.search(k) and k in spoken and k not in _STOP and k not in out:
                out.append(k)
    return out[:limit]


def normalize(data: dict, subject: str, style: str, language: str) -> Script:
    multi = style in MULTI_SPEAKER
    raw_scenes = data.get("scenes") or []
    scenes: list[Scene] = []
    for s in raw_scenes:
        if isinstance(s, str):
            s = {"narration": s}
        narration = clean_narration(str(s.get("narration", "")))
        # Remove punctuation that makes Edge TTS insert inconsistent dramatic pauses.
        narration = re.sub(r"\s*\.{2,}\s*", ", ", narration)
        narration = re.sub(r"\s*[—–]\s*", ", ", narration)
        narration = re.sub(r",\s*,+", ",", narration).strip(" ,")
        if narration and narration[-1] not in ".!?。！？":
            narration += "."
        if not narration:
            continue
        query = _clean_tag(s.get("search_query") or "") or subject
        scenes.append(Scene(narration=narration, search_query=truncate_words(query, 60),
                            image_prompt=str(s.get("image_prompt") or query).strip(),
                            speaker=_speaker(s.get("speaker")) if multi else "A",
                            emphasis=_emphasis(s.get("emphasis"), narration), emoji=one_emoji(s.get("emoji"))))
    if not scenes:
        raise ValueError("script has no narration")
    limit = 20 if style == "chat" else 12
    while len(scenes) > limit:  # merge the shortest same-speaker neighbours to keep cuts watchable
        pairs = [k for k in range(len(scenes) - 1) if scenes[k].speaker == scenes[k + 1].speaker]
        if not pairs:
            break
        i = min(pairs, key=lambda k: len(scenes[k].narration) + len(scenes[k + 1].narration))
        a, b = scenes[i], scenes.pop(i + 1)
        a.narration = f"{a.narration} {b.narration}"

    title = re.sub(r"#\w+", "", strip_emoji(str(data.get("title") or subject)))
    title = re.sub(r"[<>\"“”]", "", title).strip(" '-:")
    title = truncate_words(title or subject.title(), 90)
    if style == "reddit" and scenes:
        # The Reddit card's first spoken line is the post title, not a competing second hook.
        scenes[0].narration = title.rstrip(".!?") + "."

    hook = re.sub(r"[<>\"“”]", "", strip_emoji(str(data.get("hook_text") or ""))).strip()
    hook = truncate_words(hook, 48) if hook else truncate_words(title, 40)

    hashtags, seen = ["#shorts"], {"#shorts"}
    for h in data.get("hashtags") or []:
        h = _clean_hashtag(h)
        if h and h.lower() not in seen:
            seen.add(h.lower())
            hashtags.append(h)
    hashtags = hashtags[:6]

    tags, total, seen_t = [], 0, set()
    for t in list(data.get("tags") or []) + [subject, "shorts"]:
        t = truncate_words(_clean_tag(t), 60)
        cost = len(t) + (2 if " " in t else 0) + 1
        if t and t.lower() not in seen_t and total + cost <= 450:  # YouTube's tag limit is 500 chars
            seen_t.add(t.lower())
            tags.append(t)
            total += cost

    if style == "reddit":
        # Keep only tags grounded in this story; discard unrelated SEO bait from the model.
        story_words = {w.lower() for w in re.findall(r"\w+", " ".join(
            [title, str(data.get("topic") or subject)] + [sc.narration for sc in scenes])) if len(w) >= 5}
        generic = {"relato", "ficcion", "historia", "historias", "shorts", "narracion", "espanol",
                   "reddit", "misterio", "cotidiano"}
        relevant = []
        for tag in tags:
            words = {w.lower() for w in re.findall(r"\w+", tag) if len(w) >= 5}
            if words & generic or any(
                a == b or (len(a) >= 5 and len(b) >= 5 and (a.startswith(b[:5]) or b.startswith(a[:5])))
                for a in words for b in story_words
            ):
                relevant.append(tag)
        tags = relevant
        # These are generated fictional dramatizations, never verified Reddit testimonies.
        tags = [t for t in tags if not re.search(
            r"\b(historia real|caso real|testimonio real|reddit real|true story|real story)\b", t, re.I)]

    category = str(data.get("category") or "education").lower()
    if category not in CATEGORIES:
        category = "education"

    cast = [truncate_words(re.sub(r"[<>\"{}\[\]]", "", strip_emoji(str(c))).strip(), 24)
            for c in (data.get("cast") or []) if str(c).strip()]
    if multi or style in CARD_STYLES:
        defaults = DEFAULT_CAST[style]
        cast = (cast + defaults[len(cast):])[:2] if len(cast) < 2 else cast[:2]
        if style == "reddit":
            # Keep the Reddit-inspired card layout without fabricating a subreddit or user identity.
            cast = ["Relato ficticio", "Narrador"]
    else:
        cast = []

    description = re.sub(r"(?<!\w)#\w+", "", strip_emoji(str(data.get("description") or ""))).strip()
    if style == "reddit" and not re.search(r"\b(fictici[oa]s?|dramatizad[oa]s?)\b", description, re.I):
        description = (description + " Relato ficticio inspirado en situaciones cotidianas.").strip()
    score = data.get("score")
    rubric = data.get("rubric") if isinstance(data.get("rubric"), dict) else {}
    return Script(
        topic=str(data.get("topic") or subject).strip(),
        title=title,
        hook_text=hook,
        scenes=scenes,
        description=description,
        hashtags=hashtags,
        tags=tags,
        category=category,
        style=style,
        language=language,
        cast=cast,
        score=int(score) if isinstance(score, (int, float)) else None,
        review=[str(x) for x in data.get("review") or []][:8],
        rubric={k: int(v) for k, v in rubric.items() if k in RUBRIC and isinstance(v, (int, float))},
    )


def word_count(text: str, language: str = "en") -> int:
    if language.split("-")[0] in ("zh", "ja"):
        return round(len(re.sub(r"\s", "", text)) / 2.2)  # ~characters per spoken "word" beat
    return len(text.split())


def write_script(llm, subject: str, settings: Settings, *, source: str = "niche",
                 avoid: list[str] | None = None, context: str = "", style: str | None = None,
                 insights: str = "", keywords: str = "") -> Script:
    style = style if style in STYLES else pick_style(settings, source)
    if llm is None:
        return offline_script(subject, settings, style)
    system, user = build_prompt(subject, style, settings, avoid or [], context, insights, keywords)
    data = llm.complete_json(system, user, SCRIPT_SCHEMA)
    script = normalize(data, subject, style, settings.language)
    log.info("Script (%s, %d words, %d scenes): %s", style, word_count(script.narration, settings.language),
             len(script.scenes), script.title)
    return script


# --------------------------------------------------------------------------------------------------
# Script Doctor — a second pass that scores the draft for retention and fixes what is weak.
# --------------------------------------------------------------------------------------------------
_GREETING = re.compile(r"^(hi|hey|hello|welcome|what'?s up|in this video|today (we|i|i'm|we're)|let'?s talk)\b", re.I)
_CTA = re.compile(r"\b(follow|comment|subscribe|share|like|save|tell me|let me know|which one|would you)\b", re.I)
_FILLER = re.compile(r"\b(basically|actually|literally|really|very|just|kind of|sort of|you know|honestly)\b", re.I)
_NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                     r"(thir|four|fif|six|seven|eigh|nine)teen|(twen|thir|for|fif|six|seven|eigh|nine)ty|"
                     r"hundred|thousand|million|billion|trillion|half|twice|dozen|percent)\b", re.I)
_COMMON = {"about", "after", "again", "because", "before", "being", "could", "every", "first", "their", "there",
           "these", "thing", "things", "those", "which", "while", "would", "other", "still", "where", "really"}
FACTUAL_STYLES = {"facts", "listicle", "myth", "news", "explainer", "quiz"}


def lint_script(script: Script, settings: Settings) -> list[str]:
    """Deterministic checks a retention editor would make, so the review never misses the obvious ones."""
    out: list[str] = []
    lang = script.language.split("-")[0]
    english = lang == "en"
    hook = script.scenes[0].narration if script.scenes else ""
    opening = re.split(r"(?<=[.!?。！？])\s+", hook.strip(), maxsplit=1)[0]  # the first spoken sentence
    n_hook = word_count(opening, script.language)
    if script.style not in CARD_STYLES and script.style not in MULTI_SPEAKER and n_hook > 16:
        out.append(f"The first spoken sentence is {n_hook} words; a scroll-stopping opening is under 14.")
    if english and _GREETING.search(hook.strip()):
        out.append("The hook opens with a greeting or 'in this video' instead of the most interesting line.")
    target = scene_plan(script.style, settings.target_seconds)[0]
    n = word_count(script.narration, script.language)
    if target and abs(n - target) > 0.15 * target:
        out.append(f"About {n} words for a {settings.target_seconds}-second video (~{target} words fit).")
    ending = " ".join(sc.narration for sc in script.scenes[-2:])
    if english and script.scenes and not (_CTA.search(ending) or "?" in ending):
        out.append("The ending has no call to action (comment, follow or a question).")
    if script.style == "reddit" and script.scenes:
        expected = script.title.rstrip(".!?") + "."
        if script.scenes[0].narration != expected:
            out.append("Scene 1 must exactly match the title in Reddit mode.")
    for k, sc in enumerate(script.scenes, 1):
        if sc.narration.endswith(("...", "…", "—", "–", ";", ":")):
            out.append(f"Scene {k} ends with punctuation that can create an awkward voice pause.")
        if sc.narration.count(",") > 2:
            out.append(f"Scene {k} has too many comma pauses; rewrite it as natural spoken sentences.")
    if script.style == "reddit" and script.scenes:
        expected = script.title.rstrip(".!?") + "."
        if script.scenes[0].narration != expected:
            out.append("Scene 1 must exactly match the title in Reddit mode.")
    for k, sc in enumerate(script.scenes, 1):
        if sc.narration.endswith(("...", "…", "—", "–", ";", ":")):
            out.append(f"Scene {k} ends with punctuation that can create an awkward voice pause.")
        if sc.narration.count(",") > 2:
            out.append(f"Scene {k} has too many comma pauses; rewrite it as natural spoken sentences.")
    if lang not in ("zh", "ja"):
        for k, sc in enumerate(script.scenes, 1):
            longest = max((len(x.split()) for x in re.split(r"[.!?]+", sc.narration)), default=0)
            if longest > 28:
                out.append(f"Scene {k} has a {longest}-word sentence; split it so it can be followed by ear.")
                break
    if english:
        topic = {w.lower() for w in re.findall(r"[A-Za-z]+", script.topic)}
        counts: dict[str, int] = {}
        for w in re.findall(r"[A-Za-z']+", script.narration.lower()):
            if len(w) > 4 and w not in _COMMON and w not in topic:
                counts[w] = counts.get(w, 0) + 1
        word, times = max(counts.items(), key=lambda kv: kv[1], default=("", 0))
        if times >= 4:
            out.append(f"'{word}' is said {times} times; vary the wording.")
        fillers = len(_FILLER.findall(script.narration))
        if fillers > 3:
            out.append(f"{fillers} filler words (basically, really, just...) slow the pace.")
        if script.style in FACTUAL_STYLES and not _NUMBER.search(script.narration):
            out.append("No concrete number anywhere; one precise figure makes facts land harder.")
    return out


def rubric_score(rubric: dict | None) -> int | None:
    """Weighted 0-100 retention score from 0-10 sub-scores (missing parts count as average)."""
    if not isinstance(rubric, dict):
        return None
    total, seen = 0.0, 0
    for key, (weight, _) in RUBRIC.items():
        try:
            v = max(0.0, min(10.0, float(rubric[key])))
            seen += 1
        except (KeyError, TypeError, ValueError):
            v = 5.0
        total += weight * v
    return round(total * 10) if seen else None


def _score_of(data: dict) -> tuple[int | None, dict[str, int]]:
    rubric = data.get("rubric")
    score = rubric_score(rubric)
    clean = ({k: max(0, min(10, int(v))) for k, v in rubric.items() if k in RUBRIC and isinstance(v, (int, float))}
             if isinstance(rubric, dict) else {})
    if score is None:  # a plain overall score (older prompts, simple models)
        try:
            score = max(0, min(100, int(data.get("score"))))
        except (TypeError, ValueError):
            score = None
    return score, clean


def review_prompt(script: Script, settings: Settings, rewrite: bool, checks: list[str] | None = None) -> tuple[str, str]:
    words, n_scenes = scene_plan(script.style, settings.target_seconds)
    lang = LANGUAGES.get(script.language, script.language)
    draft = {k: v for k, v in script.to_dict().items() if k not in ("style", "language", "score", "review", "rubric")}
    system = (
        "You are a strict story editor for high-retention YouTube Shorts. You are not rewarded for making "
        "a story more shocking; you are rewarded for making it more believable, coherent and emotionally compelling.\n\n"
        "For Reddit fiction, reject premises that feel random, absurd, contrived or like a sketch. Never accept 'the antagonist is simply evil' as sufficient motivation: show observable behaviour and a plausible source of the conflict, or keep the motive explicitly uncertain. Check "
        "cause and effect, character motivation, realistic reactions, closure of every important clue and meaningful stakes. "
        "The title, opening and narration must describe the same central situation. In Reddit mode scene 1 must exactly match the title. Check every object, clue, promise and question introduced: it must pay off or be explicitly dismissed before the ending. Flag abandoned coordinates, letters, secrets, props or reveals. The ending must explain what changed and why the characters react as they do; reject instant emotional closure without a believable action. A partnership or business deal must be explained plainly. Do not demand lots of names, dates, numbers or backstory: one or two useful details are enough. Secondary characters need only simple credible motives. Reject stiff, overwritten Spanish. Do not force twists. Remove coincidences and twists that are not earned by earlier information. Prefer a smaller, "
        "credible conflict over a spectacular but unbelievable plot.\n"
        "Check for repetition against common AI story formulas: refusing a favour then being called selfish, "
        "family or friends instantly taking sides, blocked messages, silent treatment, or an antagonist with no nuance. "
        "If the plot relies on one of these without a fresh, specific reason, ask for a different story mechanism. "
        "For fictional Reddit-style stories, ensure the metadata does not claim the account is real or verified and never invent a subreddit or username. "
        "Judge whether the premise and progression are meaningfully distinct from common AI story templates. "
        "Check that the Spanish sounds natural in Spain, that the narrator sounds like a real person, "
        "and that the ending creates a genuine dilemma rather than a generic engagement request.\n"
        "Preserve strong material. Fix only what is weak. Preserve the requested language, format and JSON schema.\n\n"
        "Return a single valid JSON object and nothing else."
    )
    rubric = "\n".join(f"- {k}: {why}" for k, (_, why) in RUBRIC.items())
    found = ("Automatic checks already found:\n" + "\n".join(f"- {c}" for c in checks) + "\n") if checks else ""
    task = (f"""Then rewrite it into the strongest version you can. Keep the same subject, format, language ({lang}),
the same JSON structure and about {words} words in about {n_scenes} scenes. Fix every issue you listed and every
automatic finding: sharpen the hook, cut filler, make only important vague lines concrete, remove any claim that may not be true,
keep the payoff for the end, and for Reddit stories end on a genuine dilemma or question without a generic follow/subscribe CTA. Remove any implausible event, arbitrary coincidence or unmotivated character action. Audit the evidence: make sure each clue proves only what it can actually prove, and never let an alibi for the narrator automatically disprove a separate allegation about other people accessing the home. Show how rumours spread and why each person reacts as they do. Do not rely on 'the neighbour is just evil'; give the antagonist a plausible motive or make their motive honestly unknown. Put the rewritten script in "script".
Format rules to keep:
{_format_rules(script.style)}""" if rewrite else 'Return only "rubric" and "issues".')
    user = f"""Review this YouTube Short script ({STYLES[script.style]}).

{json.dumps(draft, ensure_ascii=False, indent=1)}

Grade it in "rubric" with a whole number from 0 to 10 for each of:
{rubric}
Be strict and calibrated: 5 is average, 7 is competent but flawed, 8 is genuinely strong, 9 is exceptional and 10 is almost never justified. A score of 8+ requires a fully coherent story with a satisfying ending, no abandoned setup, natural spoken Spanish and no obvious pacing or punctuation defects. Do not inflate scores for a promising premise.
List the concrete problems in "issues" (max 5, short sentences, most important first). Flag any unsupported accusation, unexplained rumour, implausible threat or convenient authority intervention.
{found}{task}"""
    return system, user


def _grade(llm, script: Script, settings: Settings) -> tuple[int | None, dict[str, int], list[str]]:
    system, user = review_prompt(script, settings, rewrite=False, checks=lint_script(script, settings))
    data = llm.complete_json(system, user, SCORE_SCHEMA, max_tokens=2000, temperature=REVIEW_TEMPERATURE)
    score, rubric = _score_of(data)
    return score, rubric, [str(i).strip() for i in data.get("issues") or [] if str(i).strip()][:5]


def review_script(llm, script: Script, settings: Settings) -> Script:
    """Score the script and (in rewrite mode) replace it with an improved version. The rewrite is graded
    again and only kept when it scores at least as well as the draft, so the stored score belongs to the
    script that is actually used (if that second grading fails, the rewrite is used with the draft's score).
    With SCRIPT_REVIEW_ROUNDS above 1 a script still below SCRIPT_TARGET_SCORE is reviewed again. Never
    fails the video: any unusable answer keeps what we have."""
    mode = settings.script_review
    if llm is None or mode == "off":
        return script
    if mode == "score":
        try:
            score, rubric, issues = _grade(llm, script, settings)
        except Exception as e:
            log.warning("Script Doctor skipped: %s", e)
            return script
        script.score, script.rubric, script.review = score, rubric, _with_checks(issues, script, settings)
        log.info("Script Doctor: %s/100%s", score if score is not None else "?", f" — {issues[0]}" if issues else "")
        return script

    best, best_score, best_rubric, best_issues = script, None, {}, []
    target = scene_plan(script.style, settings.target_seconds)[0]
    for round_no in range(1, max(1, settings.script_review_rounds) + 1):
        system, user = review_prompt(best, settings, rewrite=True, checks=lint_script(best, settings))
        try:
            data = llm.complete_json(system, user, REVIEW_SCHEMA, max_tokens=5000, temperature=REVIEW_TEMPERATURE)
        except Exception as e:
            log.warning("Script Doctor skipped: %s", e)
            break
        score, rubric = _score_of(data)
        issues = [str(i).strip() for i in data.get("issues") or [] if str(i).strip()][:5]
        if round_no == 1 or best_score is None:
            best_score, best_rubric, best_issues = score, rubric, issues
        better = None
        if isinstance(data.get("script"), dict):
            try:
                cand = normalize(data["script"], script.topic, script.style, script.language)
                n = word_count(cand.narration, script.language)
                if 0.5 * target <= n <= 1.7 * target:
                    better = cand
                else:
                    log.warning("Script Doctor rewrite ignored: %d words for a %d-word target", n, target)
            except ValueError as e:
                log.warning("Script Doctor rewrite ignored: %s", e)
        if better is None:
            break
        try:
            new_score, new_rubric, new_issues = _grade(llm, better, settings)
        except Exception as e:  # can't verify: trust the editor's rewrite, keep the draft's score
            log.warning("Script Doctor could not grade its rewrite (%s); using it", e)
            best = better
            break
        if new_score is not None and best_score is not None and new_score < best_score:
            log.info("Script Doctor rewrite scored %d, below the draft's %d: kept the draft", new_score, best_score)
            break
        best, best_score = better, new_score if new_score is not None else best_score
        best_rubric, best_issues = new_rubric, new_issues  # never show the draft's sub-scores for the rewrite
        if best_score is not None and best_score >= settings.script_target_score:
            break
    best.score, best.rubric = best_score, best_rubric
    best.review = _with_checks(best_issues, best, settings)
    changed = "rewritten" if best is not script else "kept"
    log.info("Script Doctor: %s/100, %s%s", best_score if best_score is not None else "?", changed,
             f" — {best.review[0]}" if best.review else "")
    return best


def _with_checks(issues: list[str], script: Script, settings: Settings) -> list[str]:
    """The editor's remaining notes, then up to three automatic findings it didn't already mention."""
    out = list(issues)
    for c in lint_script(script, settings)[:3]:
        if len(out) >= 8:
            break
        out.append(f"Check: {c}")
    return out


# --------------------------------------------------------------------------------------------------
# Translation — one idea, many languages, same footage.
# --------------------------------------------------------------------------------------------------
def translate_script(llm, script: Script, language: str) -> Script:
    lang = LANGUAGES.get(language, language)
    src = {k: v for k, v in script.to_dict().items() if k not in ("style", "language", "score", "review", "rubric")}
    system = ("You are a native-level translator and YouTube Shorts adapter. You reply with a single JSON "
              "object and nothing else.")
    user = f"""Adapt this YouTube Short into {lang}.

{json.dumps(src, ensure_ascii=False, indent=1)}

Rules:
- Translate title, hook_text, cast, description and every scene's narration into natural spoken {lang},
  the way a native creator would say it (not word for word). Keep numbers and names accurate.
- Keep EXACTLY {len(script.scenes)} scenes in the same order, with the same speaker for each.
- Keep search_query and image_prompt unchanged (English).
- emphasis: the same key words in {lang}, copied exactly from your translated narration.
- Hashtags and tags in {lang} where people search in {lang}, otherwise English.
Return the same JSON structure."""
    data = llm.complete_json(system, user, SCRIPT_SCHEMA, temperature=0.4)  # faithful, not creative
    out = normalize(data, script.topic, script.style, language)
    if len(out.scenes) != len(script.scenes):
        raise ValueError(f"translation to {language} has {len(out.scenes)} scenes, expected {len(script.scenes)}")
    for mine, theirs in zip(out.scenes, script.scenes):
        mine.search_query, mine.image_prompt, mine.speaker = theirs.search_query, theirs.image_prompt, theirs.speaker
    out.category = script.category
    if script.style in CARD_STYLES:
        out.cast = list(script.cast)  # fictional card labels are kept as authored
    return out


LOCALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"language": {"type": "string"}, "title": {"type": "string"},
                               "description": {"type": "string"}},
                "required": ["language", "title", "description"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["items"],
    "additionalProperties": False,
}


def localize_metadata(llm, script: Script, languages: list[str]) -> dict[str, dict[str, str]]:
    """The title and description in other languages, for YouTube's per-language metadata: viewers whose
    YouTube is set to one of them see the video under a title in their own language. One LLM call."""
    langs = [x for x in dict.fromkeys(languages) if x and x != script.language]
    if not langs:
        return {}
    names = ", ".join(f"{x} ({LANGUAGES.get(x.split('-')[0], x)})" for x in langs)
    system = ("You are a native-level translator for YouTube creators. You reply with a single JSON object "
              "and nothing else.")
    user = f"""Translate this YouTube Short's title and description into each of these languages: {names}.

Title: {script.title}
Description: {script.description}

Write them the way a native creator in that language would (not word for word), and keep names and numbers
exact. Title: max 90 characters, no hashtags, no quotes. Description: the same sentences, no hashtags.
Return JSON: {{"items": [{{"language": code, "title": ..., "description": ...}}, ...]}} with the codes above."""
    data = llm.complete_json(system, user, LOCALIZE_SCHEMA, max_tokens=4000, temperature=0.3)
    out: dict[str, dict[str, str]] = {}
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("language") or "").strip()
        title = re.sub(r"#\w+", "", strip_emoji(str(item.get("title") or ""))).strip(" '\"-:")
        if code in langs and title:
            desc = re.sub(r"(?<!\w)#\w+", "", strip_emoji(str(item.get("description") or ""))).strip()
            out[code] = {"title": truncate_words(title, 90), "description": desc}
    return out


def load_script(path: str | Path, settings: Settings) -> Script:
    """Read a script you wrote or edited yourself (e.g. the ``script.json`` of an earlier video) and
    clean it up exactly like an AI-written one, so it can be rendered without calling an LLM."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object with 'title' and 'scenes'")
    return script_from_data(data, settings, fallback_subject=Path(path).stem)


def script_from_data(data: dict, settings: Settings, fallback_subject: str = "my video") -> Script:
    subject = str(data.get("topic") or data.get("title") or fallback_subject)
    style = data.get("style") if data.get("style") in STYLES else "facts"
    if style not in MULTI_SPEAKER and any(_speaker(s.get("speaker")) == "B" for s in data.get("scenes") or []
                                          if isinstance(s, dict)):
        style = "dialogue"
    language = str(data.get("language") or settings.language)
    return normalize(data, subject, style, language)


# --------------------------------------------------------------------------------------------------
# Offline writer — lets `demo` produce a real video with no API keys at all.
# --------------------------------------------------------------------------------------------------
_DEMO = {
    "title": "Octopuses Are Basically Aliens",
    "hook_text": "THIS ANIMAL HAS 3 HEARTS",
    "scenes": [
        ("An octopus has three hearts, and one of them stops when it swims.", "octopus swimming",
         ["three hearts"], "🐙"),
        ("Its blood is blue, because it carries oxygen with copper instead of iron.", "blue ocean water",
         ["blue", "copper"], "🩸"),
        ("Most of its neurons are not in its head. They are spread through its eight arms.", "octopus tentacles",
         ["neurons", "eight"], "🧠"),
        ("Each arm can taste what it touches, using thousands of sensors in its suckers.", "octopus suckers closeup",
         ["taste"], "👅"),
        ("And it changes color in a split second to vanish against the reef.", "coral reef fish", ["vanish"],
         "🫥"),
        ("Which fact surprised you most? Follow for more.", "deep sea diver", [], "🤯"),
    ],
    "description": "Three hearts, blue blood and arms that can taste. The octopus might be the strangest "
                   "animal on Earth. Which fact surprised you most?",
    "hashtags": ["#octopus", "#ocean", "#animals", "#facts"],
    "tags": ["octopus facts", "ocean animals", "marine biology", "weird animals", "animal facts"],
    "category": "education",
}

_DEMO_DIALOGUE = [
    ("A", "Wait, octopuses have three hearts?", "octopus swimming"),
    ("B", "Three. And one of them stops beating every time it swims.", "octopus underwater"),
    ("A", "That can't be healthy.", "coral reef"),
    ("B", "It's why they'd rather crawl. Swimming wears them out.", "octopus crawling"),
    ("A", "Okay, but why is their blood blue?", "blue ocean water"),
    ("B", "Copper. Their blood carries oxygen with copper instead of iron.", "deep sea"),
    ("A", "So they're basically aliens.", "jellyfish glowing"),
    ("B", "Pretty much. Follow for more ocean weirdness.", "ocean waves"),
]

_DEMO_REDDIT = [
    ("Am I wrong for feeding my neighbor's cat every night for a whole year?", "orange cat window"),
    ("Every evening at seven, this orange cat sat outside my kitchen door and cried like it hadn't eaten in days.",
     "cat door"),
    ("So I bought him food. Good food. It became our little routine.", "cat eating"),
    ("Last week my neighbor knocked and asked why her cat was getting so fat.", "front door"),
    ("Turns out she feeds him at six. The family across the street feeds him at eight.", "suburban street"),
    ("He has been eating three dinners a night, at three different houses.", "fat cat sleeping"),
    ("We made a group chat. He is on a diet now, and he is furious about it.", "grumpy cat"),
    ("Would you have kept feeding him? Follow for the update.", "cat sunset"),
]

_DEMO_CHAT = [
    ("A", "are you still at the aquarium", "aquarium tunnel"),
    ("B", "yeah why", "aquarium fish"),
    ("A", "the octopus tank. look at it", "octopus tank"),
    ("B", "it's empty??", "empty aquarium"),
    ("A", "it's not empty. look closer", "coral reef"),
    ("B", "omg it's on the glass. it was the same color as the rock", "octopus camouflage"),
    ("A", "they can change color in under a second", "octopus color"),
    ("B", "that's actually terrifying", "dark ocean"),
    ("A", "wait till you hear it has three hearts", "octopus swimming"),
    ("B", "ok follow for part 2", "ocean waves"),
]


def offline_script(subject: str, settings: Settings, style: str = "facts") -> Script:
    s = (subject or "").strip()
    if style in MULTI_SPEAKER:
        lines = _DEMO_DIALOGUE if style == "dialogue" else _DEMO_CHAT
        data = dict(_DEMO, topic="octopus superpowers", cast=DEFAULT_CAST[style] if style == "dialogue"
                    else ["Maya", "Me"],
                    scenes=[{"speaker": sp, "narration": n, "search_query": q, "image_prompt": q}
                            for sp, n, q in lines])
        if style == "chat":
            data.update(title="She Was Staring At An Empty Tank", hook_text="IT WAS NEVER EMPTY")
        else:
            data.update(title="Wait, Octopuses Have Three Hearts?", hook_text="3 HEARTS?!")
        return normalize(data, "octopus superpowers", style, "en")
    if style == "reddit":
        data = dict(_DEMO, topic="a cat with three families", title="He Was Eating Three Dinners A Night",
                    hook_text="THREE DINNERS A NIGHT", cast=["r/confessions", "u/quiet_otter22"],
                    description="My neighbor's cat had a secret. Would you have kept feeding him?",
                    hashtags=["#redditstories", "#cats", "#storytime"],
                    tags=["reddit stories", "cat story", "funny cat", "storytime", "confession"],
                    category="entertainment",
                    scenes=[{"narration": n, "search_query": q, "image_prompt": q} for n, q in _DEMO_REDDIT])
        return normalize(data, "a cat with three families", "reddit", "en")
    if not s or "octopus" in s.lower() or s.lower() in {"demo", "random"}:
        d = _DEMO
        data = dict(d, topic="octopus superpowers",
                    scenes=[{"narration": n, "search_query": q, "image_prompt": q, "emphasis": e, "emoji": m}
                            for n, q, e, m in d["scenes"]])
        return normalize(data, "octopus superpowers", "facts", "en")
    lines = [
        f"Most people think they know {s}. They don't.",
        f"The story of {s} is stranger than it looks.",
        "The details surprised even the experts who studied it.",
        "And one small fact changes how you see the whole thing.",
        "Would you have guessed that? Follow for more.",
    ]
    data = {
        "topic": s, "title": f"The Truth About {s.title()}", "hook_text": "YOU WON'T EXPECT THIS",
        "scenes": [{"narration": n, "search_query": s, "image_prompt": s} for n in lines],
        "description": f"A quick look at {s}. What would you add?",
        "hashtags": ["#facts"], "tags": [s, "facts"], "category": "education",
    }
    return normalize(data, s, style if style not in MULTI_SPEAKER else "facts", settings.language)
