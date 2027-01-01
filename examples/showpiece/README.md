# None of this was filmed

A 33.5 second film made only with Coldblood: a ship in the haze turns out to be a model on a desk, and the beam
of a projector then takes the room apart into clay, wire and the source code that drew it.

| Shot | Time | What changes | Camera | Light | Sound |
|---|---|---|---|---|---|
| ship | 0 to 9 s | A huge ship becomes a model on a desk | 74 to 40 mm, one pull back | Low sun through haze | Wind, rope, then the quiet of a room |
| glass | 9 to 10.7 s | The room is inside the lens | 85 mm, slow slide | Soft source sliding along the glass | Clock |
| watch | 10.7 to 12.3 s | Engraving catches the light | 90 mm | The same source | Watch |
| compass | 12.3 to 14 s | The light leaves the worn metal | 80 mm | The same source | Clock slows |
| start | 14 to 16.6 s | A projector wakes in the dark | 42 mm | Blue dusk, then its own lamp | Motor, film |
| beam | 16.6 to 28.45 s | The shadow sails on the wall; the room becomes clay, wire, code | 24 mm, turning after the beam | Only the beam | Motor, chord |
| card | 28.45 to 33.5 s | "None of this was filmed." and the measured numbers | Black | None | Silence, last chord |

Colour: gold, amber, then blue dusk against a warm beam, grey clay, black and white.

```
./fetch.ps1 -Out assets            # models, surfaces and sky from Poly Haven, all CC0
showpiece --assets assets --at 0,18.7,25     # stills
showpiece --assets assets --sound mix.wav    # writes mix.wav and, at -14 LUFS, mix.wav.wav
showpiece --assets assets --out out          # the film; --rough takes fewer samples
```

`--fact1` and `--fact2` are the two lines of the card; give them what you measured.
