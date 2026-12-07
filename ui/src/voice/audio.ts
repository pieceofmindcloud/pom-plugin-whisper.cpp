/**
 * The microphone at 16 kHz mono: frames of PCM for the wake word and the
 * command, encoded as WAV for Whisper. Only what the screen asks for leaves
 * the browser, and only to this node.
 */

export const SAMPLE_RATE = 16000;

export type Microphone = {
  /** Called with every new frame (about 128 ms of audio). */
  onFrame: (handler: (frame: Float32Array) => void) => void;
  stop: () => void;
};

/** Opens the microphone; the browser asks the person first. */
export async function openMicrophone(): Promise<Microphone> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("this browser gives no microphone here (it needs HTTPS or localhost)");
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const context = new AudioContext();
  const source = context.createMediaStreamSource(stream);
  // ScriptProcessor is deprecated but needs no separate worklet module, which
  // a plugin screen bundled as one file cannot ship.
  const processor = context.createScriptProcessor(4096, 1, 1);
  const ratio = context.sampleRate / SAMPLE_RATE;
  let handler: (frame: Float32Array) => void = () => {};
  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer.getChannelData(0);
    const out = new Float32Array(Math.floor(input.length / ratio));
    for (let i = 0; i < out.length; i += 1) {
      // average the samples each output sample covers (a cheap low-pass)
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      for (let j = start; j < end; j += 1) sum += input[j];
      out[i] = sum / Math.max(1, end - start);
    }
    handler(out);
  };
  source.connect(processor);
  processor.connect(context.destination);
  return {
    onFrame: (next) => {
      handler = next;
    },
    stop: () => {
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
    },
  };
}

/** Root mean square of a frame: how loud it is. */
export function loudness(frame: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < frame.length; i += 1) sum += frame[i] * frame[i];
  return Math.sqrt(sum / Math.max(1, frame.length));
}

/** Joins frames into one buffer. */
export function concat(frames: Float32Array[]): Float32Array {
  const total = frames.reduce((n, f) => n + f.length, 0);
  const out = new Float32Array(total);
  let at = 0;
  for (const frame of frames) {
    out.set(frame, at);
    at += frame.length;
  }
  return out;
}

/** 16-bit PCM WAV of mono samples at `SAMPLE_RATE`. */
export function encodeWav(samples: Float32Array): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (at: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) view.setUint8(at + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}
