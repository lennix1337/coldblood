# tracked-phone

Ten seconds: a hand holds a phone in a park and an invented walking app runs on its screen. Then the phone leaves the
footage and turns in 3D.

The screen is found by its green colour and tracked in every frame. The app goes in behind the fingers, under the
reflections of the glass, with the blur and grain of the footage. At the end the same phone is rebuilt as a solid
object that starts exactly where the real one was.

## Footage

The footage is not in the repository. `prepare.ps1` downloads it.

- Video: [Hand Holding Phone](https://www.pexels.com/video/hand-holding-phone-12280159/), video 12280159 on Pexels
- Author: Mger Akopian
- Licence: [Pexels licence](https://www.pexels.com/license/). Free to use and change, credit not required. It may not be
  sold or redistributed on its own, which is why the repository only holds the script.

## Run

```powershell
.\examples\tracked-phone\prepare.ps1 -Out out\media
.\build.ps1 -Package examples\tracked-phone -Out bin
.\bin\tracked_phone.exe --media out\media --out out
```

- `--format wide|square|tall` lays the film out for 16:9, 1:1 or 9:16.
- `--at 2.0,6.5` renders stills instead of the film.

The track is written to `<out>/track_<width>x<height>.txt`, one line of four corners per frame, and read again on the
next run. Delete it to track anew. To correct the track by hand, copy it to `track_<width>x<height>.keys.txt`, move the
corners of any frame and add the word `key` to its line. The correction fades into the frames around it, or runs in a
straight line from one key to the next.
