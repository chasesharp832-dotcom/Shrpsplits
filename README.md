# Multitrack studio

A browser multitrack mixer for rehearsal and mixing.

- **Mixer:** upload a song and an AI model running in your browser splits it into vocals, drums, bass and other instruments. Each part gets its own volume slider, mute and solo.
- **Studio:** upload your own recordings as separate tracks, drag them on a timeline to sync them, and set color, name, volume and pan for each one.
- Click track (BPM, tap tempo, time signature, count-in, sound, volume), saved mixes, projects, and WAV/MP3 export.

Everything runs in the visitor's browser. Projects and audio are saved in that browser (IndexedDB). There is no server.

## Running it

It is a static site. Serve the folder with any static host (GitHub Pages, or `npx http-server .` locally) and open `index.html`.

AI separation works best in desktop Chrome, Edge or Safari with WebGPU. On first use it downloads about 230 MB of model data. Phones often run out of memory.

## Credits and licenses

- Stem separation: [Demucs](https://github.com/facebookresearch/demucs) (Hybrid Transformer v4, 4 stems) by Meta, via the ONNX port in [demucs-js](https://github.com/bakkot/demucs-js) (MIT code). `sep/apply.js`, `sep/dsp.js` and `sep/wav-utils.js` come from demucs-js.
- **The model weights in `model/` are derived from weights Meta provides for personal and research use only.** Keep this site free and non-commercial.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.23.0 (MIT) in `ort/`.
- MP3 export uses [lamejs](https://github.com/zhuker/lamejs) (LGPL-3.0), loaded from cdnjs.
