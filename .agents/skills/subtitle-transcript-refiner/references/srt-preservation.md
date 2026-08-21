# SRT preservation rules

## Structural invariants

- Keep the original cue identifiers, timestamp lines, cue order, and blank-line separation unless a correction genuinely requires a structural change.
- Keep original line breaks by default. They often encode speaker changes or intended on-screen placement.
- Preserve HTML-like tags such as `<font color="...">`, `<i>`, `<b>`, and `<u>`, plus SSA/ASS override fragments if present.
- Preserve non-dialogue markers, speaker prefixes, leading dashes, and musical-note conventions unless the audio disproves them.
- Retain the source encoding when practical and always write a valid SRT readable as UTF-8.

## Colored and multi-speaker cues

Treat styled spans and styled lines as speaker ownership. Edit words inside the existing wrapper rather than rebuilding or reordering tags. Put newly restored words inside the color/style span belonging to the speaker who says them. Do not decide speaker identity from ASR text alone; use the official styling, dialogue turn order, and audio.

First determine whether the official SRT establishes a speaker-label convention through colors, explicit names, or comparable speaker markers. When clearly audible dialogue has no corresponding official cue and its speaker cannot be established, do not omit it merely because attribution is uncertain. If the official track labels speakers, keep the added dialogue uncolored and prefix it `(unknown speaker)`. If the official track does not label speakers, add the dialogue as ordinary unlabeled text without the prefix. If an official cue already provides speaker styling, preserve that styling instead of adding the unknown marker.

When one cue contains two speakers, preserve each speaker's line and styling. If ASR merges their speech, split the recovered wording according to audible turns and the official speaker boundaries.

## Fidelity decisions

The target is closer to verbatim closed captions than broadcast condensation. Restore clearly audible fillers, repetitions, false starts, vocatives, particles, and clause endings when they affect what was said. Normal punctuation and capitalization may remain editorial rather than phonetic.

ASR is fallible with names, overlapping dialogue, music, and source-separated artifacts. Prefer an official word over a conflicting ASR guess unless the audio or repeated evidence clearly supports the change. Never manufacture a word solely to make a sentence grammatical.

If restored text becomes dense, keep the accurate wording even when it exceeds ordinary broadcast concision. First use available space across the existing adjacent cue group. Flag cases that would require retiming, splitting, or adding cues rather than making an unrequested structural change.
