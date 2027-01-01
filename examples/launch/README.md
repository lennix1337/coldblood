# One value at a time

A 18.3 second launch video made only with Coldblood. The code stands beside the scene, one value changes, and the
scene is what that code renders: the lamp, the lid, the colour of the product, the distance of the lens. The lens
then enters the laptop, where the launch video of an invented planner, Ebb, plays, and one more value moves
the meeting in it. The code undoes itself to end.

The code in the picture is read from `takes.blood`, the file that drives the film.

| Time | What changes | Camera | Light | Sound |
|---|---|---|---|---|
| 0 to 0.55 s | Nothing yet: a dark desk and `lamp: 0.0` | 35 mm, from the chair | Moon | A quiet room, keys |
| 0.55 to 1.75 s | `lamp: 1.0` | The same | Warm lamp against the moon | A switch |
| 1.75 to 3.65 s | `lid: 108.0`: the screen lights the keys | The same | The blue screen joins | Keys |
| 3.65 to 5.2 s | `sea: 0xFF5A3C`: the product and its light on the desk turn coral | The same | Coral | Three notes |
| 5.2 to 6.5 s | `distance: 0.30` | Into the screen | The screen fills the frame | Water |
| 6.5 to 9.55 s | Ebb: attention is a tide, and a meeting sits on its crest | The picture of the product | Coral sky | A waltz, a headline to a bar |
| 9.55 to 10.95 s | `meeting: 14.5`: the meeting and the real work trade places | The same | The same | A wave |
| 10.95 to 12.2 s | The tide fills the picture with the name | The same | Coral | The wave breaks |
| 12.2 to 13.8 s | `distance: 1.25` | Back to the chair | The room again | The waltz rings out |
| 13.8 to 15.1 s | `lid: 0.0` | The same | The screen goes | The lid cuts the music |
| 15.1 to 18.3 s | `lamp: 0.0`, and the name | The same | Moon | The three notes, home |

```
../showpiece/fetch.ps1 -Out assets      # models, surfaces and light from Poly Haven, all CC0
launch --assets assets --at 1.3,10.1   # stills
launch --assets assets --sound mix.wav  # writes mix.wav and, at -14 LUFS, mix.wav.wav
launch --assets assets --out out        # the film; --rough takes fewer samples
```

`--source` is the path of `takes.blood`; `--pace` and `--facts` are the line under the code and the last line of the
film. Give them what you measured.
