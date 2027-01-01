# None of this was filmed

A 31.7 second film made only with Coldblood: a ship in the haze turns out to be a model on a desk, and while
a projector throws its shadow on the wall, the room comes apart into clay, wire and the source code that drew it.

| Shot | Time | What changes | Camera | Light | Sound |
|---|---|---|---|---|---|
| ship | 0 to 9 s | A huge ship becomes a model on a desk | 74 to 40 mm, one pull back | Low sun through haze | Wind, rope, then the quiet of a room |
| glass | 9 to 10.3 s | The room is inside the lens | 85 mm, slow slide | Soft source sliding along the glass | Clock |
| watch | 10.3 to 11.2 s | Engraving catches the light | 90 mm | The same source | Watch |
| compass | 11.2 to 12.2 s | The light leaves the worn metal | 80 mm | The same source | Clock slows |
| start | 12.2 to 14.8 s | A projector wakes in the dark | 42 mm | Blue dusk, then its own lamp | Motor, film |
| beam | 14.8 to 26.65 s | The shadow stands on the wall; the room becomes clay, wire, code | 24 mm, one slow push | Only the beam | Motor, chord |
| card | 26.65 to 31.7 s | "None of this was filmed." and the measured numbers | Black | None | Silence, last chord |

Colour: gold, amber, then blue dusk against a warm beam, grey clay, black and white.

```
./fetch.ps1 -Out assets            # models, surfaces and sky from Poly Haven, all CC0
showpiece --assets assets --at 0,18.7,25     # stills
showpiece --assets assets --sound mix.wav    # writes mix.wav and, at -14 LUFS, mix.wav.wav
showpiece --assets assets --out out          # the film; --rough takes fewer samples
```

`--fact1` and `--fact2` are the two lines of the card; give them what you measured.
