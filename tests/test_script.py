import json
from pathlib import Path

import pytest

from purffle_shorts.config import Settings
from purffle_shorts.llm import extract_json
from purffle_shorts.script import SCRIPT_SCHEMA, build_prompt, load_script, normalize, offline_script


@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Sure! Here it is:\n{"a": 1}\nHope that helps.',
    '{"a": 1,}',
])
def test_extract_json_variants(text):
    assert extract_json(text) == {"a": 1}


def test_normalize_cleans_everything():
    data = {
        "topic": "Octopus", "title": '"Octopus Secrets" #shorts 🐙', "hook_text": "3 HEARTS?!",
        "scenes": [
            {"narration": "[Hook] Narrator: Octopuses have three hearts! 🐙 #facts", "search_query": "octopus",
             "image_prompt": "an octopus"},
            {"narration": "", "search_query": "x", "image_prompt": "x"},
            "Plain string scene works too.",
        ],
        "description": "Wow. #octopus", "hashtags": ["octopus", "#Ocean Life", "#shorts", "#octopus"],
        "tags": ["a" * 70] + [f"tag{i}" for i in range(200)], "category": "nonsense",
    }
    s = normalize(data, "octopus", "facts", "en")
    assert s.scenes[0].narration == "Octopuses have three hearts!"
    assert len(s.scenes) == 2
    assert s.title == "Octopus Secrets"
    assert all(sc.narration.endswith((".", "!", "?")) for sc in s.scenes)
    assert s.hashtags[0] == "#shorts" and "#OceanLife" in s.hashtags
    assert len([h for h in s.hashtags if h.lower() == "#octopus"]) == 1
    assert sum(len(t) + 1 for t in s.tags) <= 500
    assert s.category == "education" and s.category_id == "27"
    assert "#" not in s.description


def test_normalize_merges_too_many_scenes():
    data = {"scenes": [{"narration": f"Sentence {i}.", "search_query": "q", "image_prompt": "p"} for i in range(20)]}
    s = normalize(data, "x", "facts", "en")
    assert len(s.scenes) == 12
    assert s.narration.count("Sentence") == 20


def test_reddit_normalize_aligns_title_and_removes_bad_pause_marks_and_irrelevant_tags():
    s = normalize({
        "title": "Cuidé la planta de mi vecino",
        "scenes": [
            {"narration": "Otra frase de gancho..."},
            {"narration": "Encontré una carta — y entendí el motivo"},
            {"narration": "¿Habrías guardado el secreto?",}
        ],
        "tags": ["planta de hortensia", "guanabana", "relato de ficcion", "vecinos"],
    }, "cuidar una planta", "reddit", "es")
    assert s.scenes[0].narration == "Cuidé la planta de mi vecino."
    assert "..." not in s.narration and "—" not in s.narration
    assert s.scenes[1].narration.endswith(".")
    assert "guanabana" not in s.tags
    assert "planta de hortensia" in s.tags
    assert "relato de ficcion" in s.tags


def test_offline_script_is_complete():
    s = offline_script("", Settings())
    assert s.title and len(s.scenes) >= 4 and s.hashtags[0] == "#shorts"


def test_prompt_mentions_language_and_length():
    system, user = build_prompt("space", "facts", Settings(language="es", target_seconds=30), ["Old title"])
    assert "Spanish" in user and "78 words" in user and "Old title" in user
    assert "JSON" in system
    assert set(SCRIPT_SCHEMA["required"]) >= {"title", "scenes", "hashtags"}


def test_load_script_cleans_like_an_ai_script(tmp_path):
    f = tmp_path / "mine.json"
    f.write_text(json.dumps({"title": "My Own Script #viral", "style": "not-a-style", "hashtags": ["cats"],
                             "scenes": [{"narration": "Cats sleep a lot.", "search_query": "sleeping cat"}]}))
    sc = load_script(f, Settings())
    assert sc.title == "My Own Script" and sc.style == "facts"
    assert sc.hashtags[:2] == ["#shorts", "#cats"] and sc.topic == "My Own Script #viral"
    assert sc.scenes[0].image_prompt == "sleeping cat"


def test_load_script_rejects_non_objects(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("[1, 2]")
    with pytest.raises(ValueError):
        load_script(f, Settings())


@pytest.mark.parametrize("path", sorted((Path(__file__).parent.parent / "examples").glob("*.json")))
def test_shipped_examples_load(path):
    sc = load_script(path, Settings())
    assert len(sc.scenes) >= 4 and sc.hook_text and all(s.image_prompt for s in sc.scenes)


def test_narration_cleanup_turns_dashes_into_clean_pauses():
    from purffle_shorts.utils import clean_narration
    assert clean_narration("packed with copper — not iron.") == "packed with copper, not iron."
    assert clean_narration("blue–green , really ?") == "blue, green, really?"
    assert clean_narration("It ends here —.") == "It ends here."
    assert clean_narration("[Hook] Wow! #facts 🐙") == "Wow!"


def test_reddit_style_is_explicitly_fictional_and_has_originality_review():
    from purffle_shorts.script import RUBRIC, review_prompt

    s = normalize({
        "title": "Am I wrong for keeping the key?",
        "scenes": [{"narration": f"Scene {i} tells what happened."} for i in range(6)],
        "description": "A difficult situation.",
        "cast": ["r/real-looking", "u/made-up"],
    }, "neighbour key", "reddit", "es")
    assert s.cast == ["Relato ficticio", "Narrador"]
    assert "ficticio" in s.description.lower()
    assert "originality" in RUBRIC
    assert "coherence" in RUBRIC
    assert "closure" in RUBRIC
    assert sum(weight for weight, _ in RUBRIC.values()) == pytest.approx(1.0)
    system, user = review_prompt(s, Settings(language="es"), rewrite=False)
    assert "never invent a subreddit or username" in system.lower()
    assert "same central situation" in system.lower()
    assert "do not demand lots of names" in system.lower()
    assert "do not reward extra detail" in user.lower()
    assert "abandoned coordinates" in system.lower()
    assert "no obvious pacing or punctuation defects" in user.lower()
