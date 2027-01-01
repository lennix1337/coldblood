# One value at a time

An 18 second launch video made only with Coldblood. The code stands beside the picture from the first frame, one
value changes, and the picture is what that code renders. First the desk obeys: the lamp, the lid, the colour of the
product on the screen. Then the lens enters the laptop, which plays three films of other kinds, each with one value
of its own code changed: an island of blocks, a phone in a real hand, and an app ad. The code undoes itself to end.

The code in the picture is read from `takes.blood`, which drives the desk, and from the `main.blood` of the other
examples. Each of those films is rendered twice, with the old and the new value of its `Edit` in `takes.blood`, and the
picture passes from one render to the other when the value changes.

| Time | What changes | Picture | Sound |
|---|---|---|---|
| 0 to 0.5 s | Nothing yet: a dark desk and `lamp: 0.0` | 35 mm, from the chair, moonlight | A quiet room, keys |
| 0.5 to 1.5 s | `lamp: 1.0` | Warm lamp against the moon | A switch |
| 1.5 to 3.0 s | `lid: 108.0` | The screen of Ebb, an invented planner, lights the keys | The hinge stops |
| 3.0 to 4.5 s | `sea: 0xFF5A3C` | The product and its light on the desk turn coral | Three notes |
| 4.5 to 5.65 s | `inside: true` | The lens goes into the laptop, where the next film already plays | Air |
| 5.65 to 9.0 s | `GATHER` 9.0 to 6.0 | The island of `examples/blocks` flies apart into its logo | The tune, on wood |
| 9.0 to 12.1 s | `LIFT` 9.0 to 6.0 | The app in the filmed hand of `examples/tracked-phone` comes out of the phone | Long strings |
| 12.1 to 14.5 s | `VIOLET` 0x6C4CF1 to 0xFF7A1A | The ad of `examples/app-ad` changes its accent | Short bright strings |
| 14.5 to 15.2 s | `inside: false` | Back to the chair, the ad still on the screen | Air |
| 15.2 to 16.0 s | `lid: 0.0` | The lid falls shut and knocks the desk | It cuts the tune |
| 16.0 to 18 s | `lamp: 0.0` | The dark desk and the name | The three notes, home |

```
../showpiece/fetch.ps1 -Out assets                          # models, surfaces and light from Poly Haven, all CC0
./scenes.ps1 -Nvrtc <nvrtc64_*.dll> -Out scenes        # renders the films that play in the laptop, each before and after its change
launch --assets assets --scenes scenes --code .. --at 1.3,10.5     # stills
launch --sound mix.wav                                      # writes mix.wav and, at -14 LUFS, mix.wav.wav
launch --assets assets --scenes scenes --code .. --out out  # the picture; --rough takes fewer samples
ffmpeg -i out/picture.mp4 -i mix.wav.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -movflags +faststart film.mp4
```

`--code` is the folder of the examples; `--pace` and `--facts` are the line under the code and the last lines of the
film (`|` breaks a line). Give them what you measured. The filmed hand is "Hand Holding Phone" by Mger Akopian, under
the [Pexels licence](https://www.pexels.com/license/); `tracked-phone/prepare.ps1` downloads it.
