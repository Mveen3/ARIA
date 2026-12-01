"""Select public search terms from the current request, before reading local data."""

from __future__ import annotations

import re

# Only these literals can leave the machine automatically. Unknown subjects can
# still be researched through the normal approval channel with an exact preview.
_TOPICS = frozenset("""
laptop screen display monitor flicker flickering flashes flashing brightness refresh rate
resolution tearing graphics driver drivers nvidia amd intel wayland xorg ubuntu linux
windows macos kernel suspend resume boot bluetooth wifi wireless ethernet network dns
disconnect disconnecting drops dropping slow stuttering crash crashes crashing freezing
battery charging overheating thermal fan noise audio sound microphone speaker keyboard
touchpad usb hdmi external black blank update upgrade error failed failure broken
python pip numpy pandas git docker systemd systemctl package apt cuda pytorch gcc rust
javascript typescript java sqlite sql database programming documentation release version
support current latest stable security patch memory ram swap cpu gpu disk ssd storage
webcam camera printer printing speakers headphones microphone muted distortion
tethering hotplug trackpad intermittent latency throttling hibernate hibernation
filesystem permissions denied exhausted leak full high usage power saving troubleshooting
algorithm algorithms sorting binary search recursion transformer transformers attention
machine learning neural networks embeddings cosine similarity quantization inference
photosynthesis gravity astronomy solar eclipse climate entropy mathematics physics
""".split())
_FILLER = frozenset("""
a an the is are was were of for in on to and or with about does do did what why how can
explain compare work works please me tell define describe between difference versus vs which when who
""".split())
_LOOKUP = re.compile(
    r"\b(why|how (?:do|does|can|to)|troubleshoot\w*|known (?:bug|issue)|"
    r"flicker\w*|flash(?:es|ing)|crash\w*|fail\w*|freez\w*|disconnect\w*|"
    r"drop(?:s|ping)|stutter\w*|overheat\w*|not working|won.t|stopped working|"
    r"latest|current|release|documentation|look up|search (?:the )?web|"
    r"what (?:is|are)|explain|compare)\b", re.I)
_SYMPTOM = re.compile(r"\b(?:keeps? (?:cutting out|disconnecting)|intermittent|stops? responding|"
                      r"not detected|no sound|won.t (?:charge|connect|wake)|after suspend)\b", re.I)
_PRIVATE = re.compile(
    r"[/\\@=`]|\b(?:file|files|folder|directory|document|notes?|email|password|"
    r"secret|token|credential|internal|private|confidential|my project|my repo|"
    r"previous|conversation|localhost)\b|\b[\w-]+\.[\w-]+\b", re.I)
_LOCAL_FACT = re.compile(
    r"\b(how (much|many)|what(?:'s| is) (?:my|using)|installed|available|"
    r"free space|free memory|show me|list my|which process)\b", re.I)
_OFFLINE = re.compile(r"\b(offline|no (?:web|internet|search)|without (?:the )?(?:web|internet|search\w*)|"
                      r"(?:don.t|do not|never) (?:use|search|browse|look up)(?: the)? (?:web|internet|online))\b", re.I)


def offline_request(text: str) -> bool:
    return bool(_OFFLINE.search(text))


def public_query(text: str) -> str:
    if (re.match(r"^(?:please )?(?:run|install|change|restart|delete|create|enable|disable|fix|set)\b", text, re.I)
            or offline_request(text) or _PRIVATE.search(text) or _LOCAL_FACT.search(text)
            or not (_LOOKUP.search(text) or _SYMPTOM.search(text))):
        return ""
    words = re.findall(r"[a-z]+", text.lower())
    # Canonical vocabulary order independent of private prose. Exclude pronouns,
    # names, version strings, paths, identifiers and all earlier turns.
    terms = sorted(_TOPICS.intersection(words))
    # Unknown subjects need the original wording reviewed. Searching only a
    # generic word such as "python" loses the named library or technique.
    if not _SYMPTOM.search(text) and not re.search(r"\b(?:my|this|laptop)\b", text, re.I):
        if set(words) - _TOPICS - _FILLER:
            return ""
    if not set(terms).difference({"laptop", "current", "latest", "release", "support", "version", "stable"}):
        return ""
    for phrase in ("no sound", "not detected", "after suspend", "not working"):
        if re.search(r"\b" + phrase + r"\b", text, re.I):
            terms = [word for word in terms if word not in phrase.split()] + [phrase]
    return " ".join(terms[:12])


def reviewable_topic(text: str) -> bool:
    """Allow an exact-query preview for a standalone public subject."""
    return (not offline_request(text) and not _PRIVATE.search(text) and not _LOCAL_FACT.search(text)
            and not re.search(r"\b(my|our|me|you|your|machine|computer|installed|did i|i said|i say)\b", text, re.I)
            and 2 <= len(text.split()) and len(text) <= 240)


def reviewable_question(text: str) -> bool:
    return reviewable_topic(text) and (text.rstrip().endswith("?") or bool(re.search(
        r"\b(define|describe|compare|explain|who|when|where|why|how (does|do|did|can|to)|"
        r"latest|current|release date|news about|look up|search (?:the )?web|what (?:is|are))\b", text, re.I)))
