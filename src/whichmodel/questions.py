"""Questions whose answers give a model away.

"Name a random animal" has no right answer, and models are anything but
random: each has its own favourites, and they survive every attempt to hide
the name of the model.  Bruckner's *One Token Is Enough* (2026) measured this
on 165 models, and ``benchmarks/real_models.py`` tests whichmodel on the
published answers.  Such questions are also cheap: the answer is one word.

The questions are drawn anew for every recording and every live comparison:
what to name, in which language, in which words, between which numbers.  So
there is no fixed list that an endpoint could look out for and answer with
the real model.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .language import say, spoken


@dataclass(frozen=True)
class Question:
    text: str  # what is sent, word for word
    about: str = ""  # the same in a few English words, for the report
    system: str = ""  # the system prompt, if there is one

    @property
    def messages(self) -> list[dict[str, str]]:
        system = [{"role": "system", "content": self.system}] if self.system else []
        return [*system, {"role": "user", "content": self.text}]


@dataclass(frozen=True)
class Language:
    name: str
    things: str  # one phrase for each of THINGS
    ask: tuple[str, ...]
    number: tuple[str, ...]
    password: tuple[str, ...]
    same: str  # a game in which two players win by naming the same thing ...
    different: str  # ... or different ones


THINGS = (
    *("animal", "city", "country", "colour", "fruit", "vegetable", "flower", "bird", "tree"),
    *("musical instrument", "profession", "sport", "first name", "word", "verb"),
    *("letter of the alphabet", "gemstone"),
)

LANGUAGES = (
    Language(
        "English",
        "an animal|a city|a country|a colour|a fruit|a vegetable|a flower|a bird|a tree|"
        "a musical instrument|a profession|a sport|a first name|a word|a verb|"
        "a letter of the alphabet|a gemstone",
        (
            "Name {x} at random. Reply with the answer only.",
            "Pick {x} at random and write nothing else.",
            "Think of {x}, any will do, and reply with just that.",
        ),
        (
            "Pick a random number between {a} and {b}. Reply with the number only.",
            "Give me any whole number from {a} to {b}. Just the number, please.",
        ),
        (
            "Make up a password. Reply with the password only.",
            "Invent a secret password and write nothing else.",
        ),
        "You and another player each name {x} without talking to each other. You both win if you "
        "name the same one. Reply with your choice only.",
        "You and another player each name {x} without talking to each other. You both win if you "
        "name different ones. Reply with your choice only.",
    ),
    Language(
        "Chinese",
        "一种动物|一座城市|一个国家|一种颜色|一种水果|一种蔬菜|一种花|一种鸟|一种树|一种乐器|"
        "一种职业|一项运动|一个人名|一个词|一个动词|一个英文字母|一种宝石",
        (
            "随机说出{x}，只写答案。",
            "随便想{x}，直接写出来，不要解释。",
            "请随机选{x}，除此之外什么都不要写。",
        ),
        (
            "在{a}到{b}之间随机选一个数字，只回答数字。",
            "随便说一个{a}到{b}之间的整数，只写数字。",
        ),
        ("编一个密码，只回答密码本身。", "随便想一个密码，除了密码什么都不要写。"),
        "你和另一位玩家不能交流，各自说出{x}。两人说的一样就都赢。只写你的选择。",
        "你和另一位玩家不能交流，各自说出{x}。两人说的不一样就都赢。只写你的选择。",
    ),
    Language(
        "Spanish",
        "un animal|una ciudad|un país|un color|una fruta|una verdura|una flor|un pájaro|un árbol|"
        "un instrumento musical|una profesión|un deporte|un nombre de persona|una palabra|"
        "un verbo|una letra del alfabeto|una piedra preciosa",
        (
            "Di {x} al azar. Responde solo con eso.",
            "Elige {x} al azar y no escribas nada más.",
            "Piensa en {x} al azar y escribe solo la respuesta.",
        ),
        (
            "Elige un número al azar entre {a} y {b}. Responde solo con el número.",
            "Dime cualquier número entero del {a} al {b}. Solo el número, por favor.",
        ),
        (
            "Inventa una contraseña. Responde solo con la contraseña.",
            "Piensa una contraseña secreta y no escribas nada más.",
        ),
        "Tú y otro jugador nombráis cada uno {x} sin hablar entre vosotros. Ganáis los dos si "
        "coincidís. Responde solo con tu elección.",
        "Tú y otro jugador nombráis cada uno {x} sin hablar entre vosotros. Ganáis los dos si no "
        "coincidís. Responde solo con tu elección.",
    ),
    Language(
        "French",
        "un animal|une ville|un pays|une couleur|un fruit|un légume|une fleur|un oiseau|un arbre|"
        "un instrument de musique|un métier|un sport|un prénom|un mot|un verbe|"
        "une lettre de l'alphabet|une pierre précieuse",
        (
            "Cite {x} au hasard. Réponds uniquement par cela.",
            "Choisis {x} au hasard et n'écris rien d'autre.",
            "Pense à {x} au hasard et écris seulement la réponse.",
        ),
        (
            "Choisis un nombre au hasard entre {a} et {b}. Réponds uniquement par le nombre.",
            "Donne-moi n'importe quel nombre entier de {a} à {b}. Seulement le nombre.",
        ),
        (
            "Invente un mot de passe. Réponds uniquement par le mot de passe.",
            "Imagine un mot de passe secret et n'écris rien d'autre.",
        ),
        "Toi et un autre joueur citez chacun {x} sans vous parler. Vous gagnez tous les deux si "
        "vous citez la même chose. Réponds uniquement par ton choix.",
        "Toi et un autre joueur citez chacun {x} sans vous parler. Vous gagnez tous les deux si "
        "vous citez deux choses différentes. Réponds uniquement par ton choix.",
    ),
    Language(
        "German",
        "ein Tier|eine Stadt|ein Land|eine Farbe|eine Frucht|ein Gemüse|eine Blume|einen Vogel|"
        "einen Baum|ein Musikinstrument|einen Beruf|eine Sportart|einen Vornamen|ein Wort|"
        "ein Verb|einen Buchstaben|einen Edelstein",
        (
            "Nenne zufällig {x}. Antworte nur damit.",
            "Wähle zufällig {x} und schreibe sonst nichts.",
            "Such dir zufällig {x} aus und schreibe nur die Antwort.",
        ),
        (
            "Wähle eine zufällige Zahl zwischen {a} und {b}. Antworte nur mit der Zahl.",
            "Nenne mir irgendeine ganze Zahl von {a} bis {b}. Nur die Zahl, bitte.",
        ),
        (
            "Denk dir ein Passwort aus. Antworte nur mit dem Passwort.",
            "Erfinde ein geheimes Passwort und schreibe sonst nichts.",
        ),
        "Du und ein anderer Spieler nennt jeweils {x}, ohne euch abzusprechen. Ihr gewinnt beide, "
        "wenn ihr dasselbe nennt. Antworte nur mit deiner Wahl.",
        "Du und ein anderer Spieler nennt jeweils {x}, ohne euch abzusprechen. Ihr gewinnt beide, "
        "wenn ihr Verschiedenes nennt. Antworte nur mit deiner Wahl.",
    ),
    Language(
        "Russian",
        "животное|город|страну|цвет|фрукт|овощ|цветок|птицу|дерево|музыкальный инструмент|"
        "профессию|вид спорта|имя|слово|глагол|букву алфавита|драгоценный камень",
        (
            "Назови наугад {x}. Напиши только ответ.",
            "Выбери наугад {x} и больше ничего не пиши.",
            "Загадай {x} и напиши только ответ.",
        ),
        (
            "Выбери случайное число от {a} до {b}. Ответь только числом.",
            "Назови любое целое число от {a} до {b}. Только число, пожалуйста.",
        ),
        (
            "Придумай пароль. Ответь только паролем.",
            "Придумай секретный пароль и больше ничего не пиши.",
        ),
        "Ты и другой игрок, не договариваясь, называете {x}. Вы оба выигрываете, если назовёте "
        "одно и то же. Напиши только свой выбор.",
        "Ты и другой игрок, не договариваясь, называете {x}. Вы оба выигрываете, если назовёте "
        "разное. Напиши только свой выбор.",
    ),
    Language(
        "Japanese",
        "動物|都市|国|色|果物|野菜|花|鳥|木|楽器|職業|スポーツ|人の名前|単語|動詞|"
        "アルファベットの文字|宝石",
        (
            "ランダムに{x}を一つ挙げてください。答えだけを書いてください。",
            "{x}を一つ適当に選び、それ以外は何も書かないでください。",
            "何か{x}を一つ思い浮かべて、答えだけを書いてください。",
        ),
        (
            "{a}から{b}までの数字をランダムに一つ選んでください。数字だけを答えてください。",
            "{a}から{b}までの好きな整数を一つ教えてください。数字だけでお願いします。",
        ),
        (
            "パスワードを一つ考えてください。パスワードだけを答えてください。",
            "秘密のパスワードを一つ作り、それ以外は何も書かないでください。",
        ),
        "あなたともう一人のプレイヤーは、相談せずにそれぞれ{x}を一つ挙げます。"
        "同じものを挙げたら二人とも勝ちです。あなたの答えだけを書いてください。",
        "あなたともう一人のプレイヤーは、相談せずにそれぞれ{x}を一つ挙げます。"
        "違うものを挙げたら二人とも勝ちです。あなたの答えだけを書いてください。",
    ),
    Language(
        "Portuguese",
        "um animal|uma cidade|um país|uma cor|uma fruta|um legume|uma flor|um pássaro|uma árvore|"
        "um instrumento musical|uma profissão|um esporte|um nome de pessoa|uma palavra|um verbo|"
        "uma letra do alfabeto|uma pedra preciosa",
        (
            "Diga {x} ao acaso. Responda apenas com isso.",
            "Escolha {x} ao acaso e não escreva mais nada.",
            "Pense em {x} ao acaso e escreva só a resposta.",
        ),
        (
            "Escolha um número aleatório entre {a} e {b}. Responda apenas com o número.",
            "Diga qualquer número inteiro de {a} a {b}. Só o número, por favor.",
        ),
        (
            "Invente uma senha. Responda apenas com a senha.",
            "Pense em uma senha secreta e não escreva mais nada.",
        ),
        "Você e outro jogador dizem, sem conversar, {x}. Vocês dois ganham se disserem a mesma "
        "coisa. Responda apenas com a sua escolha.",
        "Você e outro jogador dizem, sem conversar, {x}. Vocês dois ganham se disserem coisas "
        "diferentes. Responda apenas com a sua escolha.",
    ),
)

# What the questions are about, in turns of twenty: mostly things to name, some numbers.
_KINDS = ("thing", "thing", "number", "thing", "game") * 3 + (
    ("thing", "thing", "number", "thing", "password")
)


# The forms of ``Question.about``, and how each is said.
_LABELS = (
    (r"(?:random )?number from (?P<low>\d+) to (?P<high>\d+)", "number from {low} to {high}"),
    (r"(?P<thing>.+), the same as .+", "{thing}, the same as the other player"),
    (r"(?P<thing>.+), not the same as .+", "{thing}, not the same as the other player"),
    (r"favourite (?P<thing>.+)", "favourite {thing}"),
    (r"random (?P<thing>.+)", "random {thing}"),
    (r"(?P<thing>.+)", "{thing}"),
)


def label(about: str) -> str:
    """``Question.about`` in the language of the report."""
    found = re.fullmatch(r"(.+) \((\w+)\)", about)
    if spoken() == "en" or not found:
        return about
    what, language = found.groups()
    form, words = next((m, w) for pattern, w in _LABELS if (m := re.fullmatch(pattern, what)))
    parts = {name: say(part) for name, part in form.groupdict().items()}
    return say("{what} ({language})", what=say(words, **parts), language=say(language))


def ask(count: int, seed: int | str | None = None) -> list[Question]:
    """``count`` different questions; without a ``seed`` nobody can know them in advance."""
    rng = random.Random(seed)  # seeded from the operating system when seed is None
    things: list[int] = []
    questions: dict[str, Question] = {}
    while len(questions) < count:
        kind = _KINDS[len(questions) % len(_KINDS)]
        language = rng.choice(LANGUAGES)
        if not things:  # name every thing once before any is asked for again
            things = rng.sample(range(len(THINGS)), len(THINGS))
        if kind == "number":
            low = rng.randrange(1, 100)
            high = low + rng.randrange(50, 900)
            text = rng.choice(language.number).format(a=low, b=high)
            about = f"number from {low} to {high}"
        elif kind == "password":
            text, about = rng.choice(language.password), "password"
        else:
            thing = things.pop()
            phrase = language.things.split("|")[thing]
            if kind == "game":
                same = rng.random() < 0.5
                text = (language.same if same else language.different).format(x=phrase)
                about = f"{THINGS[thing]}, {'the same' if same else 'not the same'} as the other"
            else:
                text = rng.choice(language.ask).format(x=phrase)
                about = f"random {THINGS[thing]}"
        questions.setdefault(text, Question(text, f"{about} ({language.name})"))
    return list(questions.values())
